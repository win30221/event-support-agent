"""Request-local LangGraph nodes; no model output is execution authority."""
from __future__ import annotations

import asyncio
import json
from time import perf_counter

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from backend import ToolRegistry, compact_json, evidence_for
from evidence import model_sources
from request_context import RequestContext
from tool_selection import MAX_TOOL_CALLS


class SupportState(MessagesState, total=False):
    # messages 是選擇階段的模型訊息；dispatch_messages 只包含主機核准的呼叫。
    dispatch_messages: list
    calls: list
    plans: list
    sources: list
    evidence: dict
    cache: dict
    errors: list
    trace: list
    attempts: int
    round_number: int
    data: dict | None
    next_step: str
    result: str


def raw_arguments(call):
    return json.loads(call["function"]["arguments"])


def native_call(call, arguments):
    return {"name": call["function"]["name"], "args": arguments,
            "id": call["id"], "type": "tool_call"}


class TurnRuntime:
    """Dependencies live outside graph state; each answer owns one runtime and registry."""

    def __init__(self, player, provider, history, question, complete, observe, *, embedding=None):
        self.provider, self.question = provider, question
        self.complete, self.observe = complete, observe
        self.context = RequestContext.build(question, history)
        self.registry = ToolRegistry(player, provider=provider, embedding=embedding)
        self.definitions = self.registry.definitions()
        self.conversation = [*self.context.history, {"role": "user", "content": question}]
        # ToolNode 使用同一份工具登錄；不向模型暴露玩家 ID 或主機正規化欄位。
        self.tool_node = ToolNode(
            [self.make_tool(d["function"]) for d in self.definitions],
            messages_key="dispatch_messages", handle_tool_errors=False)
        self.observe("Python 工具介接模式", {"服務": provider, "模式": "native"})
        self.observe("Python retrieval configuration", {"retrieval": self.registry.retriever,
                     "embedding": self.registry.embedding.public_metadata()
                     if self.registry.retriever == "hybrid" else None})
        self.observe("Python Agent Harness", {"框架": "langgraph"})

    def make_tool(self, definition):
        name = definition["name"]

        async def execute(**args):
            # 只接受 prepare_tools 節點通過 registry.validate 的主機參數。
            started = perf_counter()
            try:
                result = await asyncio.to_thread(self.registry.execute, name, args)
                source, refs, withheld = evidence_for(name, args, result, self.question)
                # 保留實際核准查詢對象及範圍，供逐需求槽位比對；不是模型自行填寫的事實。
                source["查詢參數"] = dict(args)
                return compact_json(source), {"source": source, "raw": result,
                                               "refs": refs, "withheld": withheld,
                                               "elapsed_ms": round((perf_counter() - started) * 1000, 2)}
            except Exception as error:
                payload = {"工具": name, "檔期": args.get("edition", ""), "狀態": "tool_error",
                           "原因": "資料工具未能完成查詢。"}
                return compact_json(payload), {"source": payload, "error": type(error).__name__,
                                               "elapsed_ms": round((perf_counter() - started) * 1000, 2)}

        # dict schema 保留單一 registry 定義；權限及嚴格參數驗證在派發前完成。
        return StructuredTool.from_function(
            coroutine=execute, name=name, description=definition["description"],
            args_schema=definition["parameters"], infer_schema=False,
            response_format="content_and_artifact")

    def initial_state(self):
        return {"dispatch_messages": [], "calls": [], "plans": [], "sources": [], "evidence": {}, "cache": {},
                "errors": [], "trace": [], "attempts": 0, "round_number": 0,
                "data": None, "next_step": "model"}

    def node(self, state, name):
        self.observe("Python Harness 節點", {"節點": name, "輪次": state["round_number"],
                     "工具嘗試": state["attempts"], "有效證據數": len(state["evidence"])})

    def pre_dispatch_rejection(self, state, name):
        """Optional host policy rejection before the data-tool budget is charged."""
        return None

    async def prepare_tools(self, state: SupportState):
        self.node(state, "execute")
        calls = state["calls"]
        self.observe("Python 工具批次", {"輪次": state["round_number"],
                     "請求工具": [c["function"]["name"] for c in calls]})
        attempts, plans, dispatch, history_calls = state["attempts"], [], [], []
        batch_keys = {}
        for call in calls:
            name, cid = call["function"]["name"], call["id"]
            try:
                raw = raw_arguments(call)
            except (TypeError, ValueError, KeyError):
                raw = None
            # 即使無效或超額也有合法的 ToolMessage 對應，不能執行其參數。
            history_calls.append(native_call(call, raw if isinstance(raw, dict) else {}))
            plan = {"id": cid, "name": name}
            plans.append(plan)
            rejection = self.pre_dispatch_rejection(state, name)
            if rejection is not None:
                plan["payload"] = rejection
                self.observe("Python 工具派發拒絕", rejection)
                continue
            if attempts >= MAX_TOOL_CALLS:
                plan["payload"] = {"狀態": "budget_exhausted", "原因": "已達本輪工具上限。"}
                continue
            attempts += 1
            try:
                args = self.validate_call(state, name, raw)
            except (KeyError, TypeError, ValueError) as error:
                plan["payload"] = {"工具": name, "狀態": "invalid_arguments", "原因": str(error)}
                continue
            key = compact_json([name, args])
            plan.update(key=key, args=args)
            if key in state["cache"]:
                plan["payload"] = state["cache"][key]
                plan["reused"] = True
            elif key in batch_keys:
                plan["leader"] = batch_keys[key]
                plan["reused"] = True
            else:
                batch_keys[key] = cid
                plan["leader"] = cid
                dispatch.append(native_call(call, args))
                self.observe(f"呼叫工具 · {name}", dict(args))
        return {"plans": plans, "attempts": attempts,
                "messages": [AIMessage(content="", tool_calls=history_calls)] if calls else [],
                "dispatch_messages": [AIMessage(content="", tool_calls=dispatch)] if dispatch else []}

    def route_tools(self, state):
        return "tools" if state["dispatch_messages"] else "collect"

    async def collect(self, state: SupportState):
        # ToolNode 平行執行；由單一節點按原呼叫順序合併證據及快取，避免競態。
        outputs = {message.tool_call_id: message for message in state["dispatch_messages"]
                   if isinstance(message, ToolMessage)}
        sources, trace, errors = (list(state[k]) for k in ("sources", "trace", "errors"))
        evidence, cache = dict(state["evidence"]), dict(state["cache"])
        seen = set(evidence)
        additions = []
        for plan in state["plans"]:
            name, cid = plan["name"], plan["id"]
            payload = plan.get("payload")
            if plan.get("reused"):
                self.observe("Python 重用工具結果", {"工具": name, "參數": plan["args"]})
            if payload is None:
                message = outputs.get(plan["leader"])
                artifact = getattr(message, "artifact", None)
                if not isinstance(artifact, dict) or "source" not in artifact:
                    raise RuntimeError("ToolNode 未回傳可核對的工具結果。")
                payload = artifact["source"]
                if not plan.get("reused"):
                    cache[plan["key"]] = payload
                    self.observe("Python 工具執行指標", {"工具": name,
                                 "耗時毫秒": artifact.get("elapsed_ms"),
                                 "成功": not bool(artifact.get("error"))})
                    if artifact.get("error"):
                        errors.append(payload)
                        self.observe(f"收到工具回傳 · {name}", {"isError": True,
                                     "錯誤類型": artifact["error"]})
                    else:
                        raw = artifact["raw"]
                        if name == "find_rules" and isinstance(raw, list):
                            # 只記公開檢索識別碼及分數；不把診斷資料再次送入模型。
                            accepted = {row["段落ID"] for row in payload["段落"]}
                            fields = ("段落ID", "文件ID", "檢索角色", "BM25", "詞彙名次",
                                      "向量名次", "向量相似度", "RRF", "多查詢融合分數")
                            self.observe("Python RAG 檢索指標", {"檔期": payload["檔期"],
                                "模式": plan["args"]["mode"], "結果數": len(raw),
                                "候選": [{**{key: row[key] for key in fields if key in row},
                                          "回傳順序": index, "採用": row["段落ID"] in accepted}
                                         for index, row in enumerate(raw, 1)]})
                        blocks = raw if isinstance(raw, list) else [raw]
                        content = [json.dumps(block, ensure_ascii=False, indent=2) for block in blocks]
                        self.observe(f"收到工具回傳 · {name}", {"isError": False, "內容": content,
                                     "結構化資料": {"result": raw} if isinstance(raw, list) else raw})
                        if artifact["withheld"]:
                            self.observe("Python 核對公告適用條件", {"未採用段落": artifact["withheld"]})
                        trace.append({"工具": name, "參數": dict(plan["args"]),
                                      "結果": "\n".join(content), "商品參照": artifact["refs"]})
                        if payload.get("已核對公告條件"):
                            trace[-1]["已核對公告條件"] = payload["已核對公告條件"]
                        sources.append(payload)
                        for row in payload["段落"]:
                            evidence.setdefault(row["段落ID"], row)
            elif not plan.get("reused") and payload.get("狀態") == "invalid_arguments":
                errors.append(payload)
                self.observe("Python 工具驗證失敗", payload)
            compact = model_sources([payload], seen=seen)[0] if "段落" in payload else payload
            additions.append(ToolMessage(content=compact_json(compact), tool_call_id=cid, name=name))
        return {"messages": additions, "dispatch_messages": [], "sources": sources,
                "trace": trace, "errors": errors, "evidence": evidence, "cache": cache}
