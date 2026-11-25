"""Check the exact Ollama wire contract without running a model server."""
import json
import unittest
from unittest.mock import patch

import httpx

from business_replies import FACT_DEFINITION
from model_client import TransientModelError, acompletion
from ollama_native_tools import native_tool_reply


class NativeOllamaTests(unittest.IsolatedAsyncioTestCase):
    async def test_round_trip_preserves_schema_scope_and_usage(self):
        inbox = []
        def endpoint(req):
            inbox.append(json.loads(req.content))
            return httpx.Response(200, json={"model": "local", "done": True, "done_reason": "stop",
                "prompt_eval_count": 12, "eval_count": 3, "message": {"role": "assistant", "content": "",
                    "thinking": "private", "tool_calls": [{"function": {"name": "submit_answer", "arguments": {}}}]}})
        settings = {"base_url": "http://localhost:11434", "model": "local", "temperature": 0,
                    "num_ctx": 8192, "num_predict": 2048, "reasoning": False,
                    "client_kwargs": {"transport": httpx.MockTransport(endpoint), "timeout": 5}}
        msgs = [{"role": "user", "content": "我想查活動規則"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "function": {"name": "find_rules", "arguments": '{"edition":"current"}'}},
                    {"id": "b", "function": {"name": "find_rules", "arguments": {"edition": "previous"}}}]},
                {"role": "tool", "tool_call_id": "a", "content": "first"},
                {"role": "tool", "tool_call_id": "b", "content": "second"}]
        row = await native_tool_reply(settings, msgs, [FACT_DEFINITION])
        body = inbox[0]
        self.assertEqual(body["tools"], [FACT_DEFINITION])
        self.assertFalse(body["stream"])
        self.assertFalse(body["think"])
        self.assertEqual(body["options"], {"temperature": 0, "num_ctx": 8192, "num_predict": 2048})
        self.assertEqual(body["messages"][1]["tool_calls"][0]["function"]["arguments"], {"edition": "current"})
        self.assertEqual([(m["tool_name"], m["tool_call_id"]) for m in body["messages"][2:]],
                         [("find_rules", "a"), ("find_rules", "b")])
        self.assertEqual(row["tool_calls"][0]["function"]["name"], "submit_answer")
        self.assertEqual(row["_provider_meta"]["usage"]["total_tokens"], 15)
        self.assertNotIn("thinking", row)
        self.assertNotIn("private", str(row))

    async def test_provider_failure_uses_existing_transport_error(self):
        settings = {"base_url": "http://localhost:11434", "model": "local",
                    "client_kwargs": {"transport": httpx.MockTransport(lambda req: httpx.Response(503))}}
        with patch("model_client.ollama_settings", return_value=settings):
            with self.assertRaises(TransientModelError):
                await acompletion("ollama", [], [FACT_DEFINITION], native_ollama=True)

    async def test_constrained_opening_runs_the_real_graph_and_reads_only_current_facts(self):
        from agent import answer
        from ollama_actions import ACTION_SCHEMA
        q = "我的點數還剩多少？朋友的也能查嗎？"
        actions = [{"question": f"Q{i}", "operation": "balance", "account": scope, "edition": "current",
                    "product": "", "use_previous_product": False, "previous_issue": ""} for i, scope in enumerate(("self", "other"), 1)]
        wire = {"content": json.dumps({"actions": actions}), "_provider_meta": {"done_reason": "stop"}}
        events = []
        with patch("model_client.acompletion", return_value=wire) as request:
            text, trace = await answer("A", "ollama", [
                {"role": "assistant", "content": "舊模型猜測為 123456 枚。"}], q,
                observe=lambda title, data: events.append((title, data)))
        request.assert_awaited_once()
        args, kwargs = request.await_args
        self.assertEqual(args[2], [])
        self.assertEqual(kwargs["response_schema"], ACTION_SCHEMA)
        self.assertNotIn("123456", str(args[1]))
        self.assertIn("80 枚", text)
        self.assertEqual([row["工具"] for row in trace], ["get_my_event_progress"])
        checks = dict(events)["Python 檢查回答依據"]["子問題"]
        self.assertEqual([(row["問題"], row["判定"]) for row in checks],
                         [("我的點數還剩多少？", "supported"), ("朋友的也能查嗎？", "account_limit")])

    def test_opening_rejects_foreign_questions_extra_fields_overflow_and_unregistered_operations(self):
        from ollama_actions import action_calls
        from request_context import RequestContext
        from tool_selection import MAX_BATCH
        context = RequestContext.build("可以讀紀錄嗎？", [])
        valid = {"question": "Q1", "operation": "balance", "account": "self", "edition": "current",
                 "product": "", "use_previous_product": False, "previous_issue": ""}
        for rows in ([{**valid, "question": "前一輪的問題"}], [{**valid, "player_id": "B"}],
                     [{**valid, "use_previous_product": "true"}], [{**valid, "operation": "change_balance"}], [valid] * (MAX_BATCH + 1)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                action_calls(json.dumps({"actions": rows}), context)

    async def test_same_followup_contract_for_schema_and_native_fact_tools(self):
        from agent import answer
        from tests.test_business_replies import fact
        from tests.test_business_replay import action, batch
        from tests.model_fixtures import select
        q, later = "本期的霧潮貼圖多少錢？", "那以我現在的餘額還差多少？"
        for provider in ("ollama", "openai", "nvidia"):
            if provider == "ollama":
                replies = [batch(action("item_price", "霧潮貼圖")), batch(action("redemption_gap", account="self", previous=True))]
            else:
                replies = [select(fact("Q1", "item_price", "霧潮貼圖")),
                           select(fact("Q1", "redemption_gap", account="self", use_previous=True))]
            with self.subTest(provider=provider), patch("model_client.acompletion", side_effect=replies) as model:
                price, trace = await answer("A", provider, [], q)
                history = [{"role": "user", "content": q}, {"role": "assistant", "content": price, "trace": trace}]
                text, reads = await answer("A", provider, history, later)
                self.assertEqual(model.await_count, 2)
                self.assertEqual([t["工具"] for t in reads], ["find_shop_item", "get_my_event_progress"])
                for value in ("80 枚", "20 枚", "已達價格門檻"):
                    self.assertIn(value, text)
