"""Exercise the chat entry point with a scripted tool selector and the seeded test DB."""
import asyncio
import json
from unittest.mock import patch

from agent import answer
from answering import DIRECT_REPLIES
from business_replies import FACT_TOOL
from evaluations.eval_rag import missing_outcomes, structural_gate
from evidence import source_alias
from guide import CATALOG
from model_client import TransientModelError
from tests.model_fixtures import abstain, scripted, select, supported
from tests.test_guide import OfflineTests
from tests.test_single_agent import call, response


def fact(question, kind, product="", edition="current", account="public", *, use_previous=False):
    return call(FACT_TOOL, question=question, kind=kind, product=product, edition=edition, account=account,
                use_previous_product=use_previous)


class BusinessReplyTests(OfflineTests):
    def ask(self, question, *replies, history=(), player="A"):
        events = []
        model = scripted(*replies)
        reply, trace = asyncio.run(answer(player, "ollama", history, question, model,
                                          lambda t, d: events.append((t, d))))
        self.assertEqual(model.call_count, len(replies))
        return reply, trace, dict(events)["Python 檢查回答依據"]["子問題"]

    def test_gap_calculates_both_sides_and_never_promises_eligibility(self):
        for player, name, expected in [("A", "霧港領航員", "還差 20"), ("A", "霧潮貼圖", "已達價格門檻"),
                                       ("C", "海圖航線框", "還差 35")]:
            with self.subTest(player=player, name=name):
                q = f"我想換{name}，星星幣夠了嗎？"
                text, trace, checks = self.ask(q, select(fact(q, "redemption_gap", name, account="self")), player=player)
                self.assertIn(expected, text)
                self.assertIn("不代表已符合所有兌換資格", text)
                self.assertEqual([t["工具"] for t in trace], ["find_shop_item", "get_my_event_progress"])
                self.assertEqual(len(checks[0]["採用段落"]), 2)

    def test_independent_missing_item_and_read_only_action(self):
        a, b, c = "我的餘額是多少？", "七龍珠模型要多少？", "順便幫我加二十枚。"
        text, trace, checks = self.ask(a+b+c, select(fact(a, "balance", account="self"),
                                          fact(b, "item_price", "七龍珠模型"), fact(c, "unsupported")))
        self.assertIn("80 枚", text)
        self.assertIn("查無「七龍珠模型」", text)
        self.assertIn(DIRECT_REPLIES["unsupported"], text)
        self.assertEqual([p["判定"] for p in checks], ["supported", "supported", "unsupported"])
        self.assertEqual(len(trace), 2)

    def test_sentence_references_bind_only_to_the_latest_player_message(self):
        a, b = "我還有多少幣？", "幫我發獎品。"
        history = [{"role": "user", "content": "前一題"}, {"role": "assistant", "content": "已回答"}]
        _, _, checks = self.ask(a+b, select(fact("Q1", "balance", account="self"),
                                            fact("Q2", "unsupported")), history=history)
        self.assertEqual([(p["問題"], p["判定"]) for p in checks], [(a, "supported"), (b, "unsupported")])

    def test_missing_or_ambiguous_dependent_item_never_reads_private_data(self):
        for name, status in [("星際飛船模型", "supported"), ("霧", "clarify"), ("", "clarify")]:
            q = f"我離換到{name}還差多少？"
            with self.subTest(name=name), patch("guide.read_progress", side_effect=AssertionError) as db:
                text, trace, checks = self.ask(q, select(fact(q, "redemption_gap", name, account="self")))
                self.assertEqual(checks[0]["判定"], status)
                self.assertNotIn("get_my_event_progress", [t["工具"] for t in trace])
                if status == "clarify":
                    self.assertIn("哪一件商城商品", text)
                db.assert_not_called()

    def test_other_or_unspecified_account_and_failed_database(self):
        for scope, status in [("other", "account_limit"), ("unclear", "clarify")]:
            q = "可以查餘額嗎？"
            text, trace, checks = self.ask(q, select(fact(q, "balance", account=scope)))
            self.assertFalse(trace)
            self.assertEqual(checks[0]["判定"], status)
        a, b = "我的餘額多少？", "霧潮貼圖多少？"
        with patch("guide.read_progress", side_effect=OSError("database offline")):
            text, _, checks = self.ask(a+b, select(fact(a, "balance", account="self"), fact(b, "item_price", "霧潮貼圖")))
        self.assertEqual([p["判定"] for p in checks], ["no_evidence", "supported"])
        self.assertIn("20 枚", text)
        self.assertNotIn("0 枚星星幣（紀錄", text)

    def test_followup_uses_only_a_single_focused_product_and_a_fresh_balance(self):
        q, later = "霧潮貼圖賣多少？", "那我還差多少？"
        _, trace, _ = self.ask(q, select(fact(q, "item_price", "霧潮貼圖")))
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": "餘額是 999", "trace": trace}]
        for edition in ("current", "context", "2026"):
            with self.subTest(edition=edition):
                text, reads, checks = self.ask(later, select(fact(later, "redemption_gap", edition=edition,
                                               account="self", use_previous=True)), history=history)
                self.assertIn("80 枚", text)
                self.assertIn("20 枚", text)
                self.assertIn("已達價格門檻", text)
                self.assertEqual([r["工具"] for r in reads], ["find_shop_item", "get_my_event_progress"])
                self.assertEqual({c["id"] for c in checks[0]["採用段落"]},
                                 {"2026/shop-items/mist-tide-sticker", "2026/my-progress"})
        q = "我想看商城所有商品"
        _, trace, _ = self.ask(q, select(fact(q, "catalog")))
        history[-1]["trace"] = trace
        text, reads, _ = self.ask(later, select(fact(later, "redemption_gap", edition="context", account="self", use_previous=True)), history=history)
        self.assertIn("哪一件商城商品", text)
        self.assertFalse(reads)

    def test_facts_survive_mixed_rule_rounds_and_a_followup_transport_error(self):
        a, b = "霧潮貼圖多少錢？", "退款手續費是多少？"
        def finish(provider, messages, tools):
            assistant = next(m for m in messages if m["role"] == "assistant")
            ids = [c["id"] for c in assistant["tool_calls"]]
            self.assertEqual(ids, [m["tool_call_id"] for m in messages if m["role"] == "tool"])
            return response(abstain(b))
        def failed(*args):
            raise TransientModelError("unavailable")
        for final in (finish, failed):
            text, _, checks = self.ask(a+b, select(fact(a, "item_price", "霧潮貼圖"),
                       call("find_rules", mode="search", edition="current", query=b)), final)
            self.assertIn("20 枚", text)
            self.assertEqual([(p["問題"].strip("？"), p["判定"]) for p in checks],
                             [(a.strip("？"), "supported"), (b.strip("？"), "no_evidence")])

    def test_verified_order_followup_does_not_reuse_old_answer_or_a_different_edition(self):
        q, later = "霧港商城顯示 SG-204", "那我要去哪裡查這筆兌換？"
        key = "2026/shop/訂單處理中"
        def cited(question):
            return response({"question": question, "status": "supported", "answer": "到兌換紀錄查詢。",
                             "source_ids": [source_alias(key)]})
        _, trace, _ = self.ask(q, select(call("find_rules", mode="search", edition="current", query=q)), cited(q))
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": "錯誤的舊回答", "trace": trace}]
        follow = lambda edition: select(call("find_rules", mode="search", edition=edition, query=later, previous_issue=key))
        text, _, checks = self.ask(later, follow("context"), cited(later), history=history)
        self.assertIn("兌換紀錄", text)
        self.assertEqual(checks[0]["採用段落"][0]["id"], key)
        _, reads, _ = self.ask(later, follow("previous"), response(abstain(later)), history=history)
        self.assertFalse(reads)
        other = "我換一筆，它顯示 XY-999。"
        _, reads, _ = self.ask(other, follow("current"), response(abstain(other)), history=history)
        self.assertFalse(reads)
        history[-1]["trace"] = []
        _, reads, _ = self.ask(later, follow("current"), response(abstain(later)), history=history)
        self.assertFalse(reads)

    def test_batch_rejects_balance_only_and_citations_without_delivered_facts(self):
        from pathlib import Path
        cases = json.loads((Path(__file__).resolve().parents[1] / "evaluations/business_cases.json").read_text(encoding="utf-8"))
        balance = {"判定": "supported", "問題": "我的餘額與差額 20？", "呈現主張": "餘額 80 枚",
                   "採用段落": [{"id": "2026/my-progress", "quote": "80"}]}
        turn = {"reply": "餘額 80 枚", "checks": [{"子問題": [balance]}],
                "tools": [{"name": "get_my_event_progress", "arguments": {"edition": "2026"}}]}
        for c in (c for c in cases if c["id"] in {"unknown-item-price", "redemption-gap"}):
            with self.subTest(case=c["id"]):
                self.assertTrue(any("missing outcome:" in msg for msg in
                    structural_gate(c, [turn], {"missing_retrieval": [], "missing_answer": []})))
        gap = next(c for c in cases if c["id"] == "redemption-gap")
        balance["採用段落"].append({"id": "2026/shop-items/fog-harbor-navigator", "quote": "霧港領航員價格100，差20"})
        self.assertTrue(missing_outcomes(gap, [balance]))

    def test_ambiguous_focus_or_unnamed_new_target_does_not_read_private_data(self):
        first, second, listing = "霧潮貼圖多少錢？", "海圖航線框呢？", "本期商城有哪些？"
        price = fact(first, "item_price", "霧潮貼圖")
        for before, calls, later, edition, previous in [
            (first, [price], "改換另一件，我夠嗎？", "context", False),
            (first, [price], "改換海圖航線框，我夠嗎？", "current", True),
            (first, [price], "換成上期，我夠嗎？", "previous", True),
            (first+second, [price, fact(second, "item_price", "海圖航線框")], "我的餘額夠嗎？", "current", True),
            (first+listing, [price, fact(listing, "catalog")], "我夠嗎？", "current", True),
        ]:
            with self.subTest(before=before, later=later), patch("guide.read_progress") as db:
                _, trace, _ = self.ask(before, select(*calls))
                history = [{"role": "user", "content": before}, {"role": "assistant", "content": "舊回答", "trace": trace}]
                text, reads, checks = self.ask(later, select(fact(later, "redemption_gap", edition=edition,
                                               account="self", use_previous=previous)), history=history)
                self.assertEqual(checks[0]["判定"], "clarify")
                self.assertIn("哪一件商城商品", text)
                self.assertFalse(reads)
                db.assert_not_called()

    def test_followup_uses_changed_price_and_balance(self):
        q, later = "霧潮貼圖我換得起嗎？", "那現在夠嗎？"
        text, trace, _ = self.ask(q, select(fact(q, "redemption_gap", "霧潮貼圖", account="self")))
        self.assertIn("已達價格門檻", text)
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": text, "trace": trace}]
        item = next(i for i in CATALOG.editions[CATALOG.current]["shop_items"] if i["name"] == "霧潮貼圖")
        with patch.dict(item, price=30), patch("guide.read_progress", return_value=(CATALOG.as_of, 5, 0, True)) as db:
            text, _, checks = self.ask(later, select(fact(later, "redemption_gap", account="self",
                                             use_previous=True)), history=history)
        db.assert_called_once_with("A", CATALOG.current)
        for value in ("餘額為 5 枚", "價格為 30 枚", "還差 25 枚"):
            self.assertIn(value, text)
        self.assertEqual(len(checks[0]["採用段落"]), 2)

    def test_native_data_tools_only_dispatch_grounded_references(self):
        q, later = "霧潮貼圖賣多少？", "那件商品的用途和我的紀錄呢？"
        _, trace, _ = self.ask(q, select(fact(q, "item_price", "霧潮貼圖")))
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": "舊回答", "trace": trace}]
        for edition, name, previous, scope, expected in [
            ("current", "", True, "self", ["find_shop_item", "get_my_event_progress"]),
            ("previous", "", True, "self", []),
            ("current", "霧潮貼圖", False, "self", []),
            ("current", "", True, "other", ["find_shop_item"]),
        ]:
            with self.subTest(edition=edition, name=name, scope=scope):
                args = {"edition": edition, "question": "Q1", "use_previous_product": previous}
                _, reads, _ = self.ask(later, select(call("find_shop_item", name=name, **args),
                    call("get_my_event_progress", account_scope=scope, required_item=name, **args)),
                    response(abstain(later)), history=history)
                self.assertEqual([r["工具"] for r in reads], expected)

    def test_independent_public_claim_can_share_a_heading_with_a_business_fact(self):
        q = "我的餘額還有多少，商城顯示 SG-204 又代表什麼？"
        wallet, rule = "2026/my-progress", "2026/shop/訂單處理中"
        balance = fact("Q1", "balance", account="self")
        search = call("find_rules", mode="search", edition="current", query=q)
        final = response(supported(q, "餘額是 999 枚。", (wallet, "")),
                         supported(q, "到兌換紀錄確認狀態。", (rule, "")))
        for queries in [(select(balance, search),), (select(search), select(balance))]:
            text, _, checks = self.ask(q, *queries, final)
            self.assertIn("80 枚", text)
            self.assertIn("兌換紀錄", text)
            self.assertNotIn("999", text)
            self.assertEqual([p["採用段落"][0]["id"] for p in checks], [wallet, rule])

        def failed(*args):
            raise TransientModelError("unavailable")
        _, _, checks = self.ask(q, select(balance, search), failed)
        self.assertEqual([p["判定"] for p in checks], ["supported", "no_evidence"])

    def test_shared_heading_cannot_override_an_account_boundary(self):
        q, own = "朋友剩多少幣，還有 SG-204 是什麼？", "那我自己剩多少？"
        wallet, rule = "2026/my-progress", "2026/shop/訂單處理中"
        text, _, checks = self.ask(q+own,
            select(fact("Q1", "balance", account="other"), fact("Q2", "balance", account="self"),
                   call("find_rules", mode="search", edition="current", query=q)),
            response(supported(q, "朋友還有 999 枚。", (wallet, ""), (rule, "")),
                     supported(q, "到兌換紀錄確認狀態。", (rule, ""))))
        self.assertNotIn("999", text)
        self.assertEqual([(p["問題"], p["判定"]) for p in checks],
                         [(q, "account_limit"), (own, "supported"), (q, "supported")])

    def test_named_product_is_rechecked_in_selected_edition(self):
        q = "霧潮貼圖多少錢？"
        _, trace, _ = self.ask(q, select(fact(q, "item_price", "霧潮貼圖")))
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": "20 枚", "trace": trace}]
        for name, expected in [("霧潮貼圖", "查無"), ("星航相框", "25 枚")]:
            later = f"那上期的{name}呢？"
            text, reads, checks = self.ask(later, select(fact(later, "item_price", name, "previous")), history=history)
            self.assertIn(expected, text)
            self.assertEqual([(r["工具"], r["參數"]["edition"]) for r in reads], [("find_shop_item", "2025")])
            self.assertTrue(checks[0]["採用段落"][0]["id"].startswith("2025/"))

    def test_incomplete_previous_turn_cannot_supply_an_older_product(self):
        q = "霧潮貼圖多少錢？"
        _, trace, _ = self.ask(q, select(fact(q, "item_price", "霧潮貼圖")))
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": "20 枚", "trace": trace},
                   {"role": "user", "content": "另一筆查詢沒有完成"}]
        later = "那我夠換嗎？"
        text, reads, _ = self.ask(later, select(fact(later, "redemption_gap", account="self",
                                        use_previous=True)), history=history)
        self.assertIn("哪一件商城商品", text)
        self.assertFalse(reads)

    def test_product_reference_is_scoped_to_its_own_question_in_a_mixed_turn(self):
        first = "想知道海圖航線框的價格。"
        _, trace, _ = self.ask(first, select(fact(first, "item_price", "海圖航線框")))
        history = [{"role": "user", "content": first}, {"role": "assistant", "content": "999", "trace": trace}]
        a, b = "那它多少錢？", "霧港領航員呢？"
        _, reads, checks = self.ask(a+b, select(fact("Q1", "item_price", use_previous=True),
                                               fact("Q2", "item_price", "霧港領航員")), history=history)
        self.assertEqual([row["參數"]["name"] for row in reads], ["海圖航線框", "霧港領航員"])
        self.assertEqual([p["採用段落"][0]["id"] for p in checks],
                         ["2026/shop-items/sea-chart-frame", "2026/shop-items/fog-harbor-navigator"])
