"""Shared PostgreSQL connection factory for public retrieval and business reads."""
import os

import psycopg


# 僅指向 Quickstart 建立的 loopback 示範資料庫。
DEFAULT_DEMO_DSN = "postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent"


def connect():
    dsn = os.getenv("EVENT_SUPPORT_AGENT_PG_DSN", DEFAULT_DEMO_DSN)
    if not dsn.strip():
        raise ValueError("EVENT_SUPPORT_AGENT_PG_DSN 不可為空白；可移除變數以使用本機 demo。")
    return psycopg.connect(dsn, connect_timeout=8)
