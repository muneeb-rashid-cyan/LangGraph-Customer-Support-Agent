"""
escalation_tools.py — Tools for the Escalation specialist agent.

These tools perform write operations: issuing refunds and logging complaints.
Because they have real-world consequences, the escalation_agent node routes
through human_review (interrupt/resume) before these are called.

Concepts demonstrated:
  ✅ @tool for write/mutation operations
  ✅ SQLite INSERT for persistent audit trail
  ✅ Structured return values the LLM can summarise
"""

import sqlite3
import uuid
from datetime import datetime, timezone
from langchain_core.tools import tool

DB_PATH = "ecommerce.db"


@tool
def create_refund(order_id: str, reason: str, amount: float) -> str:
    """
    Create a refund request for an order.
    Records the refund in the database with status 'pending'.
    Use this ONLY after human approval has been confirmed.
    Returns the refund request ID and confirmation details.

    Args:
        order_id: The order ID to refund (e.g. "ORD-0042")
        reason: Short description of why the refund is being issued
        amount: Refund amount in USD (must be > 0)
    """
    if amount <= 0:
        return "Error: Refund amount must be greater than 0."

    # Verify order exists
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        order = conn.execute(
            "SELECT order_id, total_amount, status FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()

        if not order:
            return f"Error: Order '{order_id}' not found."

        refund_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO refund_requests (refund_id, order_id, reason, amount, status, created_at)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (refund_id, order_id, reason, amount, now),
        )
        conn.commit()

        return (
            f"Refund request created successfully.\n"
            f"  Refund ID : {refund_id}\n"
            f"  Order     : {order_id}\n"
            f"  Amount    : ${amount:.2f}\n"
            f"  Reason    : {reason}\n"
            f"  Status    : pending (will be processed in 3-5 business days)\n"
            f"  Created   : {now}"
        )
    finally:
        conn.close()


@tool
def log_complaint(customer_email: str, subject: str, description: str, priority: str = "medium") -> str:
    """
    Log a customer complaint or escalation ticket in the support system.
    Use this for complaints, unresolved issues, or situations requiring follow-up.

    Args:
        customer_email: Customer's email address
        subject: Short summary of the complaint
        description: Full description of the issue
        priority: Ticket priority — "low", "medium", "high", or "urgent"
    """
    valid_priorities = ("low", "medium", "high", "urgent")
    if priority not in valid_priorities:
        priority = "medium"

    conn = sqlite3.connect(DB_PATH)
    try:
        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO support_tickets (ticket_id, customer_email, subject, description, priority, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'open', ?)
            """,
            (ticket_id, customer_email, subject, description, priority, now),
        )
        conn.commit()

        return (
            f"Complaint logged successfully.\n"
            f"  Ticket ID : {ticket_id}\n"
            f"  Customer  : {customer_email}\n"
            f"  Subject   : {subject}\n"
            f"  Priority  : {priority}\n"
            f"  Status    : open\n"
            f"  Created   : {now}\n"
            f"Our team will follow up within 24 hours."
        )
    finally:
        conn.close()
