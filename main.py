"""
main.py — Async CLI entry point for the LangGraph Customer Support Agent.

Concepts demonstrated:
  ✅ asyncio.run(main()) — full async entry point
  ✅ AsyncSqliteSaver — persistent checkpointing that survives process restarts
  ✅ async for event in g.astream(...) — async streaming of graph events
  ✅ interrupt() + Command(resume=...) — human-in-the-loop refund approval
  ✅ thread_id session tracking — each conversation is isolated by thread_id

Usage:
    python main.py

Sample questions to try:
    - "Where is my order ORD-0002?"
    - "What is your return policy?"
    - "I need a refund for order ORD-0001, the headphones are broken"
    - "Do you have the USB-C Hub in stock?"
    - "I want to file a complaint about my missing delivery for order ORD-0006"
    - "What payment methods do you accept?"
"""

import asyncio
import logging
import uuid
import os
import warnings

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)

from agent.graph import build_graph  # import after load_dotenv

DIVIDER = "─" * 60
CHECKPOINT_DB = "checkpoints.db"


# ── Display helpers ────────────────────────────────────────────────────────────

def print_event(event: dict) -> None:
    """Print meaningful graph events, skipping raw tool output noise."""
    messages = event.get("messages", [])
    if not messages:
        # Show planner/supervisor state updates
        if "ticket_category" in event:
            cat      = event.get("ticket_category", "")
            priority = event.get("priority", "")
            plan     = event.get("execution_plan", [])
            print(f"\n  [Planner] category={cat}, priority={priority}")
            for i, step in enumerate(plan, 1):
                print(f"    {i}. {step}")
        if "next_agent" in event:
            print(f"\n  [Supervisor] → routing to: {event['next_agent']}")
        return

    last = messages[-1]

    if isinstance(last, AIMessage):
        if last.tool_calls:
            for tc in last.tool_calls:
                args_preview = str(tc.get("args", {}))[:120]
                print(f"\n  [Tool call] {tc['name']}({args_preview})")
        elif last.content:
            print(f"\n{DIVIDER}")
            print(f"Agent:\n{last.content}")
            print(DIVIDER)

    elif isinstance(last, ToolMessage):
        preview = (last.content[:200] + "...") if len(last.content) > 200 else last.content
        print(f"\n  [Tool result]\n{preview}")


async def astream_until_interrupt(graph, input_payload, config: dict) -> bool:
    """
    Async stream the graph until completion or interrupt.
    Returns True if the graph was interrupted (human review pending).
    """
    async for event in graph.astream(input_payload, config, stream_mode="values"):
        print_event(event)

    state = await graph.aget_state(config)
    return bool(state.next)  # True = paused at interrupt


async def handle_human_review(graph, config: dict) -> None:
    """
    Surface the interrupt data to the operator, collect approval decision,
    and resume the graph with Command(resume={approved: True/False}).
    """
    state      = await graph.aget_state(config)
    interrupts = state.tasks[0].interrupts if state.tasks else []

    if not interrupts:
        return

    interrupt_data = interrupts[0].value
    summary = interrupt_data.get("summary", "Escalation action requires approval.")

    print(f"\n{'='*60}")
    print("  HUMAN REVIEW REQUIRED")
    print(f"{'='*60}")
    print(summary)

    while True:
        try:
            decision = input("\nApprove this action? (y/n): ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            decision = "n"
            print("n")

        if decision in ("y", "n"):
            break
        print("Please enter 'y' or 'n'.")

    approved = decision == "y"

    if not approved:
        print("  Action denied. The agent will compose a response without escalating.")

    # Resume the graph with the operator's decision
    interrupted = await astream_until_interrupt(
        graph, Command(resume={"approved": approved}), config
    )
    if interrupted:
        await handle_human_review(graph, config)  # nested approval round


# ── Main chat loop ─────────────────────────────────────────────────────────────

async def main():
    """
    Full async main function.

    AsyncSqliteSaver is used as an async context manager — this is the
    recommended pattern for production deployments. The checkpoint database
    persists between runs, so sessions survive process restarts.
    """
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph(checkpointer)

        # Each run of main.py starts a new session (new thread_id).
        # To resume a previous session across restarts, persist the thread_id
        # (e.g., to a file or env var) and reload it here.
        thread_id = str(uuid.uuid4())
        config    = {"configurable": {"thread_id": thread_id}}

        print(f"\n{DIVIDER}")
        print("  Customer Support Agent  |  Powered by LangGraph")
        print(f"{DIVIDER}")
        print("How can I help you today? Type 'exit' to quit.\n")
        print(f"Session ID : {thread_id[:8]}...")
        print(f"Checkpoint : {CHECKPOINT_DB} (persists between runs)\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break

            # Build the initial state for this turn.
            # add_messages reducer appends this to existing history automatically.
            initial_state = {
                "messages":           [{"role": "user", "content": user_input}],
                "ticket_category":    "",
                "execution_plan":     [],
                "requires_escalation": False,
                "priority":           "medium",
                "next_agent":         "",
                "approved":           False,
                "retry_count":        0,
            }

            print(f"\n  [Thinking...]\n")

            try:
                interrupted = await astream_until_interrupt(graph, initial_state, config)

                if interrupted:
                    await handle_human_review(graph, config)

            except Exception as exc:
                print(f"\nError: {exc}")
                logging.exception("Unhandled error during graph execution")

            print()


if __name__ == "__main__":
    asyncio.run(main())
