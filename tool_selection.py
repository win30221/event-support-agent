"""Provider-neutral tool selection; registry schemas remain authoritative."""
import json
import re


# 限制單輪查詢成本及循環深度；批次、輪數與累計工具嘗試分別設上限。
MAX_TOOL_ROUNDS = 3
MAX_TOOL_CALLS = 12
MAX_BATCH = 6

# 正規化供應商回傳格式與呼叫識別碼；真正的參數檢查由 ToolRegistry 執行。
def normalized_calls(reply, round_number):
    """Normalize provider envelopes, never execute raw model content."""
    calls = reply.get("tool_calls") or []
    if not isinstance(calls, list):
        return []
    normalized = []
    for index, call in enumerate(calls[:MAX_BATCH]):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        normalized.append({"id": f"call_{round_number}_{index}", "type": "function",
                           "function": {"name": name, "arguments": args}})
    return normalized
