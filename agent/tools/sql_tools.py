"""
sql_tools.py — Tools for the SQL specialist agent.

These tools query the SQLite database created by setup.py.
The SQL agent uses these to look up orders, customers, and inventory.

Concepts demonstrated:
  ✅ @tool decorator — turns a regular function into a LangChain tool
  ✅ Docstrings as tool descriptions — the LLM reads these to decide when to use each tool
  ✅ Direct sqlite3 queries — simple, no ORM needed for read-only lookups
"""

import sqlite3
import json
from langchain_core.tools import tool

DB_PATH = "ecommerce.db"


def _query(sql: str, params: tuple = ()) -> list[dict]:
    """Execute a SQL query and return rows as a list of dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


@tool
def lookup_order(order_id: str) -> str:
    """
    Look up a specific order by order ID.
    Returns order status, items, total amount, shipping address, and timestamps.
    Use this when a customer asks about a specific order.
    """
    rows = _query(
        """
        SELECT
            o.order_id,
            o.status,
            o.total_amount,
            o.created_at,
            o.shipped_at,
            o.delivered_at,
            c.name   AS customer_name,
            c.email  AS customer_email,
            o.shipping_address
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.order_id = ?
        """,
        (order_id,),
    )
    if not rows:
        return f"No order found with ID '{order_id}'."

    order = rows[0]

    # Fetch line items
    items = _query(
        """
        SELECT p.name, oi.quantity, oi.unit_price
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        WHERE oi.order_id = ?
        """,
        (order_id,),
    )
    order["items"] = items
    return json.dumps(order, indent=2, default=str)


@tool
def lookup_customer(identifier: str) -> str:
    """
    Look up a customer by email address or customer ID.
    Returns customer profile and their recent order history.
    Use this when you need to verify a customer's account or purchase history.
    """
    # Try email first, then customer_id
    rows = _query(
        "SELECT * FROM customers WHERE email = ? OR customer_id = ?",
        (identifier, identifier),
    )
    if not rows:
        return f"No customer found matching '{identifier}'."

    customer = rows[0]

    # Fetch last 5 orders
    orders = _query(
        """
        SELECT order_id, status, total_amount, created_at
        FROM orders
        WHERE customer_id = ?
        ORDER BY created_at DESC
        LIMIT 5
        """,
        (customer["customer_id"],),
    )
    customer["recent_orders"] = orders
    return json.dumps(customer, indent=2, default=str)


@tool
def check_stock(product_name: str) -> str:
    """
    Check current inventory levels for a product by name (partial match supported).
    Returns product details and stock quantity.
    Use this when a customer asks about product availability.
    """
    rows = _query(
        """
        SELECT product_id, name, category, price, stock_quantity, description
        FROM products
        WHERE name LIKE ?
        ORDER BY name
        LIMIT 5
        """,
        (f"%{product_name}%",),
    )
    if not rows:
        return f"No products found matching '{product_name}'."
    return json.dumps(rows, indent=2, default=str)
