"""
nodes.py — All async node functions for the Customer Support Agent.

Node execution order:
  query_planner → supervisor → [sql_agent | faq_agent | escalation_agent]
                → (optional) human_review → response_writer → END

Concepts demonstrated:
  ✅ async def nodes — all nodes are coroutines (await llm.ainvoke)
  ✅ Structured output (with_structured_output) for planner and supervisor
  ✅ Multi-agent supervisor pattern — one LLM routes to specialists
  ✅ Specialist agents — each binds its own tools and runs independently
  ✅ interrupt() + Command(resume=...) for human-in-the-loop refund approval
  ✅ ToolNode — handles tool execution boilerplate
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command
from pydantic import BaseModel

load_dotenv()

from agent.state import SupportState
from agent.tools.sql_tools import lookup_order, lookup_customer, check_stock
from agent.tools.faq_tools import search_faq
from agent.tools.escalation_tools import create_refund, log_complaint

# ── LLM instances ──────────────────────────────────────────────────────────────
# Each specialist gets its own LLM instance bound to its own tools.
# Using gpt-4o-mini for cost efficiency; swap to gpt-4o for better accuracy.

_base_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

_sql_tools     = [lookup_order, lookup_customer, check_stock]
_faq_tools     = [search_faq]
_escl_tools    = [create_refund, log_complaint]

sql_llm        = _base_llm.bind_tools(_sql_tools)
faq_llm        = _base_llm.bind_tools(_faq_tools)
escalation_llm = _base_llm.bind_tools(_escl_tools)

# Pre-built ToolNode handles tool execution for each specialist
sql_tool_node        = ToolNode(_sql_tools)
faq_tool_node        = ToolNode(_faq_tools)
escalation_tool_node = ToolNode(_escl_tools)

MAX_RETRIES = 5  # prevent infinite supervisor loops


# ── Structured output schemas ──────────────────────────────────────────────────

class PlannerOutput(BaseModel):
    """Structured output from the query_planner node."""
    ticket_category: Literal[
        "order_lookup", "shipping", "return_refund",
        "product_inquiry", "account", "complaint", "general"
    ]
    execution_plan: list[str]   # Ordered steps for agents to follow
    requires_escalation: bool   # True if issue may need a refund or formal complaint
    priority: Literal["low", "medium", "high", "urgent"]


class RouteDecision(BaseModel):
    """Structured output from the supervisor node."""
    next: Literal["sql_agent", "faq_agent", "escalation_agent", "human_review", "respond"]
    reasoning: str


# ── Node: query_planner ────────────────────────────────────────────────────────

_planner_llm = _base_llm.with_structured_output(PlannerOutput)

_PLANNER_SYSTEM = """You are a customer support ticket classifier and planner.

Your job is to analyze the customer's message and produce a structured plan:

1. ticket_category — classify the issue:
   - order_lookup      : customer asking about a specific order status/details
   - shipping          : shipping times, tracking, delivery questions
   - return_refund     : wants to return an item or get a refund
   - product_inquiry   : stock availability, product details, warranties
   - account           : login, password, account settings
   - complaint         : expressing dissatisfaction, wants to escalate
   - general           : anything else

2. execution_plan — an ordered list of 1-3 concrete steps for the agents.
   Be specific. Example: ["Look up order ORD-123", "Check return policy", "Issue refund if within 30 days"]

3. requires_escalation — set True if the customer:
   - Explicitly requests a refund
   - Reports a damaged/missing item requiring compensation
   - Wants to file a formal complaint

4. priority — assess urgency:
   - urgent : item not received, significant financial issue
   - high   : order problem or delay
   - medium : general inquiry with some frustration
   - low    : simple FAQ question
"""


async def query_planner_node(state: SupportState) -> dict:
    """
    First node — classifies the ticket and creates an execution plan.
    Uses structured output so downstream nodes get typed data, not freeform text.
    """
    messages = [SystemMessage(content=_PLANNER_SYSTEM)] + list(state["messages"])
    result: PlannerOutput = await _planner_llm.ainvoke(messages)

    return {
        "ticket_category":    result.ticket_category,
        "execution_plan":     result.execution_plan,
        "requires_escalation": result.requires_escalation,
        "priority":           result.priority,
        "retry_count":        0,
    }


# ── Node: supervisor ───────────────────────────────────────────────────────────

_supervisor_llm = _base_llm.with_structured_output(RouteDecision)

_SUPERVISOR_SYSTEM = """You are a customer support supervisor routing tickets to specialist agents.

Available agents:
  - sql_agent        : Look up order details, customer info, product stock in the database
  - faq_agent        : Answer policy/FAQ questions (shipping times, returns, payments, etc.)
  - escalation_agent : Create refunds, log formal complaints (requires human approval)
  - respond          : All information gathered — compose the final response

Routing rules:
  1. Route to sql_agent if the customer references an order ID or needs account/order data.
  2. Route to faq_agent for policy questions not yet answered.
  3. Route to escalation_agent ONLY if requires_escalation=True AND the previous agents have gathered enough info.
  4. Route to respond when all needed information is in the conversation.
  5. If retry_count >= 3, route to respond regardless.

Be decisive. Avoid routing to the same agent twice unless necessary.
"""


async def supervisor_node(state: SupportState) -> dict:
    """
    Central router — reads conversation history and decides which specialist
    to call next (or to compose the final response).
    """
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return {"next_agent": "respond"}

    context = (
        f"Ticket category: {state.get('ticket_category', 'unknown')}\n"
        f"Execution plan: {state.get('execution_plan', [])}\n"
        f"Requires escalation: {state.get('requires_escalation', False)}\n"
        f"Priority: {state.get('priority', 'medium')}\n"
        f"Retry count: {state.get('retry_count', 0)}"
    )

    messages = (
        [SystemMessage(content=_SUPERVISOR_SYSTEM)]
        + [HumanMessage(content=f"[Context]\n{context}")]
        + list(state["messages"])
    )

    result: RouteDecision = await _supervisor_llm.ainvoke(messages)

    return {
        "next_agent":  result.next,
        "retry_count": state.get("retry_count", 0) + 1,
    }


# ── Node: sql_agent ────────────────────────────────────────────────────────────

_SQL_SYSTEM = """You are a database lookup specialist for a customer support system.
You have access to the e-commerce database. Use the tools to:
  - lookup_order(order_id)         : Get full order details
  - lookup_customer(email_or_id)   : Get customer profile and order history
  - check_stock(product_name)      : Check product availability

Always call the appropriate tool to get accurate data. Do not guess order statuses.
After retrieving data, summarize the key facts clearly for the supervisor.
"""


async def sql_agent_node(state: SupportState) -> dict:
    """
    Specialist: queries the SQLite database.
    One-shot pattern: call LLM → if tool_calls → execute tools → return all messages.
    """
    messages = [SystemMessage(content=_SQL_SYSTEM)] + list(state["messages"])
    response = await sql_llm.ainvoke(messages)

    result = [response]
    if response.tool_calls:
        tool_output = await sql_tool_node.ainvoke({"messages": [response]})
        result.extend(tool_output["messages"])

    return {"messages": result}


# ── Node: faq_agent ────────────────────────────────────────────────────────────

_FAQ_SYSTEM = """You are a customer support FAQ specialist.
You have access to the company's FAQ and policy knowledge base.
Use search_faq(query) to find relevant policies and answers.

Always search before answering — do not rely on general knowledge for company policies.
Return clear, accurate policy information to help the supervisor compose the response.
"""


async def faq_agent_node(state: SupportState) -> dict:
    """Specialist: searches the FAQ/policy knowledge base."""
    messages = [SystemMessage(content=_FAQ_SYSTEM)] + list(state["messages"])
    response = await faq_llm.ainvoke(messages)

    result = [response]
    if response.tool_calls:
        tool_output = await faq_tool_node.ainvoke({"messages": [response]})
        result.extend(tool_output["messages"])

    return {"messages": result}


# ── Node: escalation_agent ─────────────────────────────────────────────────────

_ESCL_SYSTEM = """You are a customer support escalation specialist.
You handle refunds and formal complaints.

Available tools:
  - create_refund(order_id, reason, amount)          : Issue a refund request
  - log_complaint(customer_email, subject, description, priority) : File a complaint ticket

IMPORTANT: You only run AFTER human approval has been granted (approved=True).
Use the conversation history to extract the order_id, customer_email, refund amount, and reason.
"""


async def escalation_agent_node(state: SupportState) -> dict:
    """
    Specialist: creates refunds and logs complaints.
    Only executes tools after human_review approval (approved=True in state).
    """
    messages = [SystemMessage(content=_ESCL_SYSTEM)] + list(state["messages"])
    response = await escalation_llm.ainvoke(messages)

    result = [response]
    if response.tool_calls:
        tool_output = await escalation_tool_node.ainvoke({"messages": [response]})
        result.extend(tool_output["messages"])

    return {"messages": result}


# ── Node: human_review ─────────────────────────────────────────────────────────

async def human_review_node(state: SupportState) -> Command:
    """
    Pauses graph execution for human approval of escalation actions.

    Uses interrupt() to surface a summary to the operator.
    The operator resumes with Command(resume={"approved": True/False}).

    Concepts demonstrated:
      ✅ interrupt() — pauses the async graph at this node
      ✅ Command(resume=...) — operator resumes with approval data
      ✅ Conditional resume routing — approved → escalation_agent, denied → respond
    """
    # Build a summary of what requires approval
    messages = state.get("messages", [])
    last_content = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content:
            last_content = msg.content
            break

    summary = (
        f"ESCALATION APPROVAL REQUIRED\n"
        f"Priority     : {state.get('priority', 'medium')}\n"
        f"Category     : {state.get('ticket_category', 'unknown')}\n"
        f"Plan         : {state.get('execution_plan', [])}\n"
        f"Latest info  : {last_content[:300]}\n\n"
        f"Do you approve this escalation action (refund/complaint)?"
    )

    # Pause — operator sees summary and responds with approved=True/False
    decision: dict = interrupt({"summary": summary, "state_snapshot": {
        "category": state.get("ticket_category"),
        "priority": state.get("priority"),
        "plan": state.get("execution_plan"),
    }})

    approved = decision.get("approved", False)

    if approved:
        # Resume → escalation_agent will now call the tools
        return Command(
            update={"approved": True},
            goto="escalation_agent",
        )
    else:
        # Denied → skip escalation, go straight to response_writer
        return Command(
            update={"approved": False},
            goto="response_writer",
        )


# ── Node: response_writer ──────────────────────────────────────────────────────

_WRITER_SYSTEM = """You are a professional customer support agent composing the final response.

Write a clear, empathetic, and helpful reply to the customer based on all the information
gathered in this conversation. Your response should:

1. Directly address the customer's question or concern
2. Include any specific data retrieved (order status, refund ID, ticket number, etc.)
3. Explain next steps clearly
4. Be warm and professional in tone
5. Be concise — 3-5 sentences unless complexity requires more

Do NOT start with "Based on the conversation" — speak directly to the customer.
"""


async def response_writer_node(state: SupportState) -> dict:
    """Final node — composes the customer-facing response from all gathered info."""
    messages = [SystemMessage(content=_WRITER_SYSTEM)] + list(state["messages"])
    response = await _base_llm.ainvoke(messages)
    return {"messages": [response]}


# ── Edge routing functions ─────────────────────────────────────────────────────

def route_supervisor(state: SupportState) -> str:
    """
    Conditional edge after supervisor_node.
    Maps state["next_agent"] to a graph node name.
    """
    next_agent = state.get("next_agent", "respond")
    mapping = {
        "sql_agent":        "sql_agent",
        "faq_agent":        "faq_agent",
        "escalation_agent": "escalation_agent",
        "human_review":     "human_review",
        "respond":          "response_writer",
    }
    return mapping.get(next_agent, "response_writer")
