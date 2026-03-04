"""
state.py — Shared state definition for the Customer Support Agent.

SupportState flows through every node in the graph. Each node reads
what it needs and returns a partial dict to update specific fields.

Key fields:
  messages           — full conversation history (add_messages reducer appends)
  ticket_category    — classified by query_planner (order, shipping, return, etc.)
  execution_plan     — ordered list of steps the planner wants agents to take
  requires_escalation — True when the planner detects a refund/complaint scenario
  priority           — "low" | "medium" | "high" | "urgent"
  next_agent         — supervisor's routing decision
  approved           — human approval decision for refund/escalation
  retry_count        — tracks supervisor loop iterations to prevent infinite loops
"""

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class SupportState(TypedDict):
    # Full conversation history — add_messages appends new messages automatically
    messages: Annotated[list, add_messages]

    # Set by query_planner node
    ticket_category: str       # e.g. "order_lookup", "shipping", "return", "complaint"
    execution_plan: list[str]  # e.g. ["lookup order", "check return policy", "issue refund"]
    requires_escalation: bool  # True → supervisor may route to escalation_agent
    priority: str              # "low" | "medium" | "high" | "urgent"

    # Set by supervisor node — tells the conditional edge where to route next
    next_agent: str            # "sql_agent" | "faq_agent" | "escalation_agent" | "human_review" | "respond"

    # Set by human_review node — True if human approved the escalation action
    approved: bool

    # Prevents infinite supervisor loops
    retry_count: int
