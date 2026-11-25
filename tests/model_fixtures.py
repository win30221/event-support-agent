"""供客服流程回歸使用的模型回覆。"""
from unittest.mock import Mock

from evidence import source_alias


def select(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def fixture_id(key):
    # Fixtures may refer to a canonical ID or a short ID read from the actual packet.
    import re
    return key if re.fullmatch(r"E[0-9a-f]{12}", key) else source_alias(key)


def supported(question, text, *citations):
    return {"question": question, "status": "supported", "answer": text,
            "source_ids": [fixture_id(key) for key, _ in citations]}


def abstain(question, status="no_evidence"):
    return {"question": question, "status": status, "answer": "", "source_ids": []}


def scripted(*replies):
    """Invoke callback replies with actual model arguments; never leak StopIteration."""
    queue = iter(replies)
    def respond(*args, **kwargs):
        try:
            step = next(queue)
        except StopIteration as error:
            raise AssertionError("Unexpected extra model call") from error
        return step(*args, **kwargs) if callable(step) else step
    return Mock(side_effect=respond)
