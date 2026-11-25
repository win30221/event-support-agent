"""Replay the official business suite through the chat entry point with scripted provider replies."""
import asyncio
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from evaluations.eval_rag import replay, structural_gate
from tests.model_fixtures import supported
from tests.test_guide import OfflineTests
from tests.test_single_agent import response


def action(operation, product="", account="public", *, question="Q1", edition="current", previous=False, issue=""):
    return {"question": question, "operation": operation, "account": account, "edition": edition,
            "product": product, "use_previous_product": previous, "previous_issue": issue}


def batch(*actions):
    return {"content": json.dumps({"actions": actions}, ensure_ascii=False)}


class BusinessReplayTests(OfflineTests):
    def test_business_acceptance_with_scripted_model_replies(self):
        folder = Path(__file__).resolve().parents[1] / "evaluations"
        cases = {case["id"]: case for case in json.loads((folder / "business_cases.json").read_text(encoding="utf-8"))}
        wallet = action("balance", account="self")
        sticker = action("item_price", "霧潮貼圖")
        lookup = action("search_rules")
        catalog = action("catalog")
        issue = "2026/shop/訂單處理中"

        def gap(product="", *, edition="current", previous=False):
            return action("redemption_gap", product, "self", edition=edition, previous=previous)

        def order_answer(question):
            return response(supported(question, "SG-204 表示請求處理中，請至兌換紀錄查詢。", (issue, "")))

        mixed = cases["business-same-sentence-rule-and-balance"]
        order = cases["business-followup-order"]
        # 只固定模型提案。工具、資料庫、答案呈現及驗收都走正式入口。
        replies = {
            "unsupported-operation": [batch(wallet), batch(action("unsupported"))],
            "mixed-operation": [batch(wallet, action("unsupported", question="Q2"))],
            "unknown-item-price": [batch(wallet, action("item_price", "七龍珠模型", question="Q2"))],
            "redemption-gap": [batch(gap("霧港領航員"))],
            "business-price": [batch(sticker)],
            "business-catalog": [batch(catalog)],
            "business-zero-balance-gap": [batch(gap("霧潮貼圖"))],
            "business-unknown-dependent": [batch(gap("星際飛船模型"))],
            "business-followup-product": [batch(sticker), batch(gap(previous=True))],
            "business-followup-new-unspecified": [batch(action("item_price", "海圖航線框")), batch(gap())],
            "business-followup-after-catalog": [batch(catalog), batch(gap(previous=True))],
            "business-followup-edition-without-name": [batch(action("item_price", "霧港領航員")),
                                                       batch(gap(edition="previous", previous=True))],
            "business-followup-cross-edition-price": [batch(sticker), batch(action("item_price", "霧潮貼圖", edition="previous"))],
            mixed["id"]: [batch(wallet, lookup), order_answer(mixed["question"])],
            order["id"]: [batch(lookup), order_answer(order["before"][0]),
                          batch(action("search_rules", edition="context", issue=issue)), order_answer(order["question"])],
            "business-other-account": [batch(action("balance", account="other"))],
        }
        self.assertEqual(set(replies), set(cases))
        for case_id, case in cases.items():
            with self.subTest(case=case_id), patch("model_client.acompletion", side_effect=replies[case_id]) as model:
                turns = []
                with redirect_stdout(StringIO()):
                    coverage = asyncio.run(replay(case, "ollama", turns))
                self.assertEqual(len(turns), len(case.get("before", [])) + 1)
                self.assertEqual(structural_gate(case, turns, coverage), [])
                self.assertEqual(model.await_count, len(replies[case_id]))
