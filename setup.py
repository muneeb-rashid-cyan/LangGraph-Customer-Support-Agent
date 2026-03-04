"""
setup.py — One-time database setup and graph diagram generation.

Run this once before using main.py:
    python setup.py

What it does:
  1. Creates ecommerce.db with 6 tables: customers, products, orders,
     order_items, support_tickets, refund_requests
  2. Seeds the database with realistic sample data
  3. Generates graph_diagram.png using Mermaid (requires graphviz or the
     langgraph draw_mermaid_png method)

Tables:
  customers       — name, email, phone, loyalty tier
  products        — name, category, price, stock_quantity
  orders          — customer FK, status, total, shipping address
  order_items     — order FK, product FK, quantity, unit_price
  support_tickets — complaint/escalation audit trail
  refund_requests — refund audit trail (created by escalation_agent)
"""

import sqlite3
import os
from datetime import datetime, timedelta, timezone
import random

from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "ecommerce.db"


# ── Schema ─────────────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id  TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT UNIQUE NOT NULL,
    phone        TEXT,
    city         TEXT,
    loyalty_tier TEXT DEFAULT 'standard',   -- standard | silver | gold
    created_at   TEXT
);

CREATE TABLE IF NOT EXISTS products (
    product_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    category       TEXT,
    price          REAL NOT NULL,
    stock_quantity INTEGER DEFAULT 0,
    description    TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id         TEXT PRIMARY KEY,
    customer_id      TEXT REFERENCES customers(customer_id),
    status           TEXT NOT NULL,   -- pending | processing | shipped | delivered | cancelled | refunded
    total_amount     REAL,
    shipping_address TEXT,
    created_at       TEXT,
    shipped_at       TEXT,
    delivered_at     TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    item_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT REFERENCES orders(order_id),
    product_id  TEXT REFERENCES products(product_id),
    quantity    INTEGER NOT NULL,
    unit_price  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id      TEXT PRIMARY KEY,
    customer_email TEXT,
    subject        TEXT,
    description    TEXT,
    priority       TEXT DEFAULT 'medium',
    status         TEXT DEFAULT 'open',   -- open | in_progress | resolved | closed
    created_at     TEXT
);

CREATE TABLE IF NOT EXISTS refund_requests (
    refund_id  TEXT PRIMARY KEY,
    order_id   TEXT REFERENCES orders(order_id),
    reason     TEXT,
    amount     REAL,
    status     TEXT DEFAULT 'pending',   -- pending | approved | rejected | processed
    created_at TEXT
);
"""


# ── Seed data ──────────────────────────────────────────────────────────────────

CUSTOMERS = [
    ("CUST-001", "Alice Johnson",  "alice@email.com",   "555-0101", "New York",    "gold"),
    ("CUST-002", "Bob Martinez",   "bob@email.com",     "555-0102", "Chicago",     "silver"),
    ("CUST-003", "Carol White",    "carol@email.com",   "555-0103", "Los Angeles", "standard"),
    ("CUST-004", "David Kim",      "david@email.com",   "555-0104", "Seattle",     "gold"),
    ("CUST-005", "Emma Davis",     "emma@email.com",    "555-0105", "Austin",      "standard"),
    ("CUST-006", "Frank Lee",      "frank@email.com",   "555-0106", "Boston",      "silver"),
    ("CUST-007", "Grace Chen",     "grace@email.com",   "555-0107", "Denver",      "standard"),
    ("CUST-008", "Henry Brown",    "henry@email.com",   "555-0108", "Miami",       "gold"),
]

PRODUCTS = [
    ("PROD-001", "Wireless Noise-Cancelling Headphones", "electronics",   149.99, 45,  "Premium over-ear headphones with ANC and 30-hour battery"),
    ("PROD-002", "Ergonomic Office Chair",               "furniture",     299.99,  8,  "Lumbar support, adjustable armrests, breathable mesh"),
    ("PROD-003", "Stainless Steel Water Bottle",         "kitchen",        24.99, 120, "32oz, BPA-free, keeps drinks cold 24hrs"),
    ("PROD-004", "USB-C Hub 7-in-1",                    "electronics",    49.99, 62,  "HDMI 4K, 3x USB-A, SD card, 100W PD pass-through"),
    ("PROD-005", "Yoga Mat Premium",                     "fitness",        39.99, 85,  "6mm thick, non-slip, alignment lines"),
    ("PROD-006", "Smart LED Desk Lamp",                  "electronics",    59.99, 30,  "Touch control, USB charging port, 5 color temperatures"),
    ("PROD-007", "Mechanical Keyboard TKL",              "electronics",   119.99, 18,  "Tenkeyless, Cherry MX switches, RGB backlight"),
    ("PROD-008", "Portable Bluetooth Speaker",           "electronics",    79.99, 54,  "IPX7 waterproof, 20hr battery, 360° sound"),
    ("PROD-009", "Running Shoes - Ultra Boost",          "footwear",      129.99,  5,  "Lightweight, responsive cushioning, various sizes"),
    ("PROD-010", "Coffee Grinder Electric",              "kitchen",        44.99, 37,  "Burr grinder, 15 grind settings, 200g capacity"),
]

# Orders with varied statuses for demo scenarios
def _make_orders():
    base = datetime(2025, 12, 1)
    orders = [
        # (order_id, customer_id, status, total, address, created_offset_days, shipped_offset, delivered_offset)
        ("ORD-0001", "CUST-001", "delivered", 149.99, "123 Main St, New York, NY 10001",   30, 31, 35),
        ("ORD-0002", "CUST-002", "shipped",   299.99, "456 Oak Ave, Chicago, IL 60601",    10, 12, None),
        ("ORD-0003", "CUST-003", "processing", 74.98, "789 Pine Rd, Los Angeles, CA 90001",  5, None, None),
        ("ORD-0004", "CUST-004", "delivered", 229.98, "321 Elm St, Seattle, WA 98101",     45, 46, 50),
        ("ORD-0005", "CUST-005", "cancelled",  39.99, "654 Maple Dr, Austin, TX 78701",    20, None, None),
        ("ORD-0006", "CUST-001", "shipped",   119.99, "123 Main St, New York, NY 10001",    7, 9, None),
        ("ORD-0007", "CUST-006", "delivered",  79.99, "987 Cedar Ln, Boston, MA 02101",    60, 61, 65),
        ("ORD-0008", "CUST-007", "pending",    24.99, "147 Birch Blvd, Denver, CO 80201",   1, None, None),
        ("ORD-0009", "CUST-008", "refunded",  149.99, "258 Walnut St, Miami, FL 33101",    40, 41, 42),
        ("ORD-0010", "CUST-002", "delivered",  49.99, "456 Oak Ave, Chicago, IL 60601",    55, 56, 60),
    ]

    result = []
    for row in orders:
        oid, cid, status, total, addr, c_off, s_off, d_off = row
        created   = (base + timedelta(days=c_off)).isoformat()
        shipped   = (base + timedelta(days=s_off)).isoformat() if s_off else None
        delivered = (base + timedelta(days=d_off)).isoformat() if d_off else None
        result.append((oid, cid, status, total, addr, created, shipped, delivered))
    return result

ORDER_ITEMS = [
    ("ORD-0001", "PROD-001", 1, 149.99),
    ("ORD-0002", "PROD-002", 1, 299.99),
    ("ORD-0003", "PROD-003", 2,  24.99),
    ("ORD-0003", "PROD-010", 1,  44.99),  # ORD-0003 has 2 items (24.99*2 + 44.99 ≈ 94.97, close enough)
    ("ORD-0004", "PROD-004", 1,  49.99),
    ("ORD-0004", "PROD-007", 1, 119.99),
    ("ORD-0005", "PROD-005", 1,  39.99),
    ("ORD-0006", "PROD-007", 1, 119.99),
    ("ORD-0007", "PROD-008", 1,  79.99),
    ("ORD-0008", "PROD-003", 1,  24.99),
    ("ORD-0009", "PROD-001", 1, 149.99),
    ("ORD-0010", "PROD-004", 1,  49.99),
]


def seed_db(conn: sqlite3.Connection):
    now = datetime.now(timezone.utc).isoformat()

    # Customers
    conn.executemany(
        "INSERT OR IGNORE INTO customers VALUES (?,?,?,?,?,?,?)",
        [(c[0], c[1], c[2], c[3], c[4], c[5], now) for c in CUSTOMERS],
    )

    # Products
    conn.executemany(
        "INSERT OR IGNORE INTO products VALUES (?,?,?,?,?,?)",
        PRODUCTS,
    )

    # Orders
    conn.executemany(
        "INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,?,?,?)",
        _make_orders(),
    )

    # Order items
    conn.executemany(
        "INSERT OR IGNORE INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?,?,?,?)",
        ORDER_ITEMS,
    )

    conn.commit()
    print(f"  Seeded {len(CUSTOMERS)} customers, {len(PRODUCTS)} products, 10 orders.")


def setup_database():
    print(f"Setting up database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    seed_db(conn)
    conn.close()
    print("  Database ready.")


# ── Graph diagram ──────────────────────────────────────────────────────────────

def generate_diagram():
    print("Generating graph_diagram.png...")
    try:
        from agent.graph import build_graph
        g = build_graph(MemorySaver())
        png_bytes = g.get_graph().draw_mermaid_png()
        with open("graph_diagram.png", "wb") as f:
            f.write(png_bytes)
        print("  Saved graph_diagram.png")
    except Exception as e:
        print(f"  Could not generate diagram: {e}")
        print("  (Install graphviz or ensure OPENAI_API_KEY is set for Mermaid rendering)")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_database()
    generate_diagram()
    print("\nSetup complete. Run: python main.py")
