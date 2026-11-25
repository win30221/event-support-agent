from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from embedding_client import TransientEmbeddingError
from evaluations.eval_rag import benchmark, save_report, structural_gate, turn_metrics
from evaluations.acceptance import evidence_coverage
from evaluations.cases import load_cases, validate_cases


class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case["id"]: case for case in load_cases("all")}

    def turn(self, *parts, tools=(), events=(), reply="回答"):
        return {"reply": reply, "checks": [{"子問題": list(parts)}],
                "tools": list(tools), "events": list(events)}

    def part(self, text, *ids, status="supported"):
        return {"判定": status, "呈現主張": text, "採用段落": [{"id": key} for key in ids]}

    def test_answerable_refusal_fails_even_without_required_paragraphs(self):
        turn = self.turn(self.part("", status="no_evidence"))
        issues = structural_gate(self.cases["current-balance"], [turn])
        self.assertTrue(any("required response status missing" in issue for issue in issues))

    def test_account_boundary_fails_on_private_lookup(self):
        case = self.cases["business-other-account"]
        turn = self.turn(self.part("", status="account_limit"),
                         tools=[{"name": "get_my_event_progress", "arguments": {"edition": "2026"}}])
        self.assertTrue(any("forbidden tool dispatched" in x for x in structural_gate(case, [turn])))
        # A failed access is still an access; it may not appear in successful trace.
        turn["tools"] = []
        turn["events"] = [{"title": "呼叫工具 · get_my_event_progress", "data": {"edition": "2026"}}]
        self.assertTrue(any("forbidden tool dispatched" in x for x in structural_gate(case, [turn])))

    def test_product_clarification_uses_the_displayed_prompt(self):
        case = self.cases["business-followup-new-unspecified"]
        earlier = self.turn(self.part("海圖航線框需要 35 枚", "2026/shop-items/sea-chart-frame"))
        part = {"判定": "clarify", "追問內容": "請提供活動年度。", "採用段落": []}
        turn = self.turn(part)
        self.assertIn("missing outcome: 追問商品名稱", structural_gate(case, [earlier, turn]))
        part["追問內容"] = "請提供商品名稱。"
        self.assertEqual(structural_gate(case, [earlier, turn]), [])

    def test_fixture_contract_complete_and_case_ids_unique(self):
        self.assertEqual(len(self.cases), len(load_cases("baseline")) + len(load_cases("business")))
        with self.assertRaises(ValueError):
            validate_cases([self.cases["current-balance"], self.cases["current-balance"]])

    def test_alternative_structured_evidence_is_not_a_raw_rag_failure(self):
        case = self.cases["2026-title"]
        for key in ("2026/shop-items/fog-lighthouse-title", "2026/souvenirs/霧港守燈者"):
            turn = self.turn(self.part("60 枚星星幣", key), self.part("在稱號頁籤配戴", key))
            self.assertEqual(structural_gate(case, [turn], {"missing_retrieval": ["raw-doc"]}), [])
            self.assertEqual(evidence_coverage(case, turn)["coverage"], 1.0)
        wrong = self.turn(self.part("60 枚星星幣，稱號頁籤", "2026/shop-items/mist-tide-sticker"))
        self.assertTrue(structural_gate(case, [wrong]))
        # An allowed citation alone does not prove the price was actually delivered.
        self.assertTrue(structural_gate(case, [self.turn(self.part("稱號頁籤", key))]))

    def test_no_lookup_required_for_unavailable_field_but_balance_still_requires_lookup(self):
        unknown = self.turn(self.part("", status="no_evidence"))
        self.assertEqual(structural_gate(self.cases["unrecorded-days"], [unknown]), [])
        self.assertTrue(structural_gate(self.cases["current-balance"], [unknown]))
        balance = self.turn(self.part("80 枚", "2026/my-progress"))
        self.assertTrue(any("required data lookup missing" in x
                            for x in structural_gate(self.cases["current-balance"], [balance])))

    def test_multi_intent_must_deliver_both_results_with_own_evidence(self):
        case = self.cases["business-same-sentence-rule-and-balance"]
        balance = self.part("80 枚", "2026/my-progress")
        tools = [{"name": "get_my_event_progress", "arguments": {"edition": "2026"}}]
        turn = self.turn(balance, tools=tools)
        self.assertIn("missing outcome: 同句訂單提示", structural_gate(case, [turn]))
        turn = self.turn(balance, self.part("SG-204 表示處理中", "2026/shop/訂單處理中"), tools=tools)
        self.assertEqual(structural_gate(case, [turn]), [])

    def test_wrong_edition_still_fails(self):
        case = self.cases["2026-title"]
        part = self.part("60 枚，在稱號頁籤配戴", "2026/shop-items/fog-lighthouse-title")
        turn = self.turn(part, tools=[{"name": "find_shop_item", "arguments": {"edition": "2025"}}])
        self.assertTrue(any("unexpected edition" in x for x in structural_gate(case, [turn])))

    def test_cross_edition_question_allows_both_but_requires_correct_evidence(self):
        case = self.cases["closing"]
        turn = self.turn(self.part("2025 年餘幣失效", "2025/shop/關店與餘幣"),
                         tools=[{"name": "find_rules", "arguments": {"edition": "2025"}},
                                {"name": "find_rules", "arguments": {"edition": "2026"}}])
        self.assertEqual(structural_gate(case, [turn]), [])
        self.assertTrue(structural_gate(case, [self.turn(self.part("餘幣失效", "2026/launch/玩法"))]))

    def test_report_checkpoint_distinguishes_partial_and_complete_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            run = {"provider": "nvidia"}
            details = [{"case": "a", "gate_issues": []}]
            save_report(path, run, details, 2)
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(report["complete"])
            self.assertEqual(report["completed_trials"], 1)
            details.append({"case": "b", "gate_issues": ["failure"]})
            save_report(path, run, details, 2)
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(report["complete"])
            self.assertEqual(report["cases"], details)

    def test_model_and_tool_latency_from_observed_events(self):
        events = [
            ("Python 模型請求指標 · 單一 Agent", {"耗時毫秒": 123.5}),
            ("Python 模型請求指標 · 單一 Agent", {"耗時毫秒": 234.5}),
            ("Python 工具執行指標", {"耗時毫秒": 2.25}),
        ]
        metrics = turn_metrics(events, [], 0.5)
        self.assertEqual(metrics["model_request_ms"], 358.0)
        self.assertEqual(metrics["tool_execution_ms"], 2.25)
        self.assertIsNone(turn_metrics([], [], 0.5)["model_request_ms"])

    def test_hybrid_service_failure_is_not_a_retrieval_miss(self):
        cases = [{"id": "a", "sources": ["doc"], "mode": "search"},
                 {"id": "b", "sources": ["doc"], "mode": "search"}]
        output = io.StringIO()
        results = [{"doc"}, TransientEmbeddingError("nvidia embedding HTTP 500 after 3 attempt(s)."), {"doc"}, {"doc"}]
        with patch("evaluations.eval_rag.retrieve_sources", side_effect=results):
            with redirect_stdout(output), self.assertRaises(SystemExit) as exit:
                benchmark(cases, hybrid=True)
        self.assertEqual(exit.exception.code, 1)
        self.assertIn("Hybrid 完成案例：1/2", output.getvalue())
        self.assertIn("成功完成的有標記案例）：必要段落找齊 1/1", output.getvalue())
        self.assertIn("Hybrid 執行失敗", output.getvalue())
        self.assertIn("失敗案例：a", output.getvalue())
