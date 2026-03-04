"""
graph.py — Wires all nodes and edges into the LangGraph StateGraph.

Architecture:
    START → query_planner → supervisor
    supervisor (conditional) → sql_agent | faq_agent | escalation_agent | human_review | response_writer
    sql_agent       → supervisor   (loop back for more routing)
    faq_agent       → supervisor
    escalation_agent → supervisor
    human_review    → escalation_agent (approved) | response_writer (denied)  [via Command]
    response_writer → END

Concepts demonstrated:
  ✅ build_graph(checkpointer) — accepts any checkpointer (MemorySaver or AsyncSqliteSaver)
  ✅ conditional edges — supervisor routes dynamically based on state
  ✅ Specialist agents loop back to supervisor (multi-hop reasoning)
  ✅ interrupt/resume in human_review handled by Command (no conditional edge needed there)
"""

from langgraph.graph import StateGraph, START, END

from agent.state import SupportState
from agent.nodes import (
    query_planner_node,
    supervisor_node,
    sql_agent_node,
    faq_agent_node,
    escalation_agent_node,
    human_review_node,
    response_writer_node,
    route_supervisor,
)


def build_graph(checkpointer):
    """
    Build and compile the Customer Support Agent graph.

    Args:
        checkpointer: Any LangGraph checkpointer instance.
                      Pass MemorySaver() for development / diagram generation.
                      Pass AsyncSqliteSaver for production (survives restarts).

    Returns:
        Compiled CompiledStateGraph ready for .astream() / .ainvoke()
    """
    builder = StateGraph(SupportState)

    # ── Register nodes ─────────────────────────────────────────────────────────
    builder.add_node("query_planner",    query_planner_node)
    builder.add_node("supervisor",       supervisor_node)
    builder.add_node("sql_agent",        sql_agent_node)
    builder.add_node("faq_agent",        faq_agent_node)
    builder.add_node("escalation_agent", escalation_agent_node)
    builder.add_node("human_review",     human_review_node)
    builder.add_node("response_writer",  response_writer_node)

    # ── Define edges ───────────────────────────────────────────────────────────

    # Entry point
    builder.add_edge(START, "query_planner")

    # Planner always hands off to supervisor
    builder.add_edge("query_planner", "supervisor")

    # Supervisor routes conditionally to specialist agents or final writer
    builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "sql_agent":       "sql_agent",
            "faq_agent":       "faq_agent",
            "escalation_agent": "escalation_agent",
            "human_review":    "human_review",
            "response_writer": "response_writer",
        },
    )

    # Specialist agents loop back to supervisor for re-evaluation
    builder.add_edge("sql_agent",        "supervisor")
    builder.add_edge("faq_agent",        "supervisor")
    builder.add_edge("escalation_agent", "supervisor")

    # human_review uses Command(goto=...) so no explicit edges needed from it.
    # LangGraph handles the Command routing internally.

    # Final node exits
    builder.add_edge("response_writer", END)

    # ── Compile with checkpointer ──────────────────────────────────────────────
    # No interrupt_before needed — human_review_node uses interrupt() internally.
    # The interrupt() call inside the node pauses execution mid-node, then
    # resumes with the operator's Command(resume=...) decision.
    return builder.compile(checkpointer=checkpointer)
