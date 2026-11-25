"""Constrained first tool batch for the local Ollama provider."""
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from business_replies import FACT_TOOL, question_labels
from model_client import completion, model_step
from tool_selection import MAX_BATCH


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2000)
    operation: Literal["balance", "item_price", "catalog", "redemption_gap", "unsupported",
                       "search_rules", "overview_rules", "compare_rules", "player_progress",
                       "item_details", "service_help", "clarify"]
    account: Literal["public", "self", "other", "unclear"]
    edition: str = Field(min_length=1, max_length=80)
    product: str = Field(max_length=2000)
    use_previous_product: bool
    previous_issue: str = Field(max_length=250)


class ActionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    actions: list[Action] = Field(min_length=1, max_length=MAX_BATCH)


ACTION_SCHEMA = ActionBatch.model_json_schema()
ACTION_SCHEMA["properties"]["actions"]["items"] = ACTION_SCHEMA.pop("$defs")["Action"]
ACTION_PROMPT = """為單一活動的唯讀客服選擇可直接執行的工具。只處理「本輪」內每個獨立要求，依出現順序各給一個 action。
question 填該句的 Q 編號。同一句同時提兩個需求時，可逐字摘各自片段。operation 依玩家要得到的結果：
balance 查帳號剩幾枚。item_price 查某個商品售價，不讀帳戶。catalog 列出所有商品及各自價格；追問全部品項也用 catalog。
redemption_gap 只有同時要比較本人餘額與商品價格時才用，例如問夠不夠或還差多少。
unsupported 要客服實際送幣、加幣、改紀錄、代兌換。即使說明用途也只拒絕操作。
search_rules 查公開公告、規則、條件、錯誤碼、訂單或辦理方式；overview_rules 看活動概況；compare_rules 完整盤點規則。
player_progress 查餘額以外的個人進度；item_details 查指定商品的公開用途。非活動問題用 service_help；需求可辨但缺品名或帳號時仍選該操作，由主機追問。無法判斷需求才用 clarify。
account 用 self（本人）、other（別人）、public（公開或操作）、unclear（不明）。edition 未指定檔期填 current，上期 previous，沿用上輪檔期填 context，另指檔期填其 ID。
product 只填原句中的商品名，勿把數量、貨幣或動詞當品名。商品與檔期獨立：本句具名時 use_previous_product=false；省略品名但接著問同件商品的價格、差額或用途時，product 留空且 use_previous_product=true。換另一件未指名，或無商品需求，留空並填 false。previous_issue 只有追問上一筆已核對的訂單或錯誤才填對應公告 ID。沒有的欄位填空字串。"""


def action_messages(context):
    summary = context.public_summary()
    # 只提供主機已核對的指涉；歷史模型回答不送入首批工具選擇。
    payload = {"本輪": question_labels(context.question), "本期": summary["本期"], "上期": summary["上期"],
               "服務日期": summary["服務日期"], "可用檔期": summary["檔期"], "上輪玩家原句": context.previous_user,
               "上輪檔期": list(context.previous_editions),
               "上輪可承接單品": [{"edition": row["edition"], "name": row["name"]} for row in context.focused_products
                                  if context.previous_product(row["edition"])],
               "上輪已核對公告": [row["id"] for row in context.issue_refs]}
    return [{"role": "system", "content": ACTION_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def action_calls(raw, context):
    actions = ActionBatch.model_validate_json(raw).actions
    labels = question_labels(context.question)
    calls = []
    for action in actions:
        question = labels.get(action.question, action.question).strip()
        if not question or question not in context.question:
            raise ValueError("工具需求必須對應本輪玩家原句。")
        op = action.operation
        if op in ("search_rules", "overview_rules", "compare_rules"):
            name = "find_rules"
            args = {"edition": action.edition, "mode": op.removesuffix("_rules"), "query": question,
                    "previous_issue": action.previous_issue}
        elif op == "player_progress":
            name = "get_my_event_progress"
            args = {"edition": action.edition, "account_scope": action.account, "required_item": action.product,
                    "question": question, "use_previous_product": action.use_previous_product}
        elif op == "item_details":
            name = "find_shop_item"
            args = {"edition": action.edition, "name": action.product, "question": question,
                    "use_previous_product": action.use_previous_product}
        else:
            name = FACT_TOOL
            args = {"question": question, "kind": op, "edition": action.edition,
                    "product": action.product, "account": action.account, "use_previous_product": action.use_previous_product}
        calls.append({"id": f"choice-{len(calls)+1}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


async def opening_reply(context, observe, num_predict):
    reply = await model_step("ollama", action_messages(context), [], completion, observe,
                             "活動工具選擇", response_schema=ACTION_SCHEMA, num_predict=num_predict)
    # 先保留供應商長度及停止原因；不執行截斷或驗證失敗的提案。
    meta = reply.get("_provider_meta", {})
    calls = []
    if meta.get("done_reason") != "length":
        try:
            calls = action_calls(reply.get("content", ""), context)
        except (ValueError, TypeError) as error:
            observe("Python 活動工具提案無效", {"原因": str(error)[:500]})
    return {**reply, "content": "", "tool_calls": calls}
