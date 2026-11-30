"""Deterministic acceptance of current Single Agent results, independent of retrieval mode."""
import re

CONTRACT_VERSION = 2
STATUSES = frozenset(("supported", "no_evidence", "clarify", "account_limit",
                      "unsupported", "service_help"))
DATA_TOOLS = frozenset(("find_rules", "find_shop_item", "list_shop_items",
                        "get_my_event_progress", "calculate"))


def final_checks(turn):
    checks = turn.get("checks") or []
    return checks[-1].get("子問題", []) if checks else []


def adopted_ids(parts):
    return {cite["id"] for part in parts if part.get("判定") == "supported"
            for cite in part.get("採用段落", [])}


def missing_groups(groups, ids):
    # Each inner group is OR; distinct groups are AND. Never accept an arbitrary
    # citation or another edition just because the answer looks similar.
    return [list(group) for group in groups if not set(group).intersection(ids)]


def evidence_coverage(case, turn):
    groups = case["acceptance"]["evidence_groups"]
    ids = adopted_ids(final_checks(turn))
    missing = missing_groups(groups, ids)
    return {"required_groups": groups, "adopted": sorted(ids), "missing_groups": missing,
            "coverage": (len(groups) - len(missing)) / len(groups) if groups else None}


def _missing_outcomes(outcomes, parts):
    issues = []
    for outcome in outcomes:
        status = outcome.get("status", "supported")
        for part in parts:
            if part.get("判定") != status:
                continue
            ids = {cite["id"] for cite in part.get("採用段落", [])}
            text = part.get("追問內容" if status == "clarify" else "呈現主張", "")
            if (not missing_groups(outcome["source_groups"], ids)
                    and all(re.search(pattern, text) for pattern in outcome.get("patterns", []))):
                break
        else:
            issues.append("missing outcome: " + outcome["label"])
    return issues


def missing_outcomes(case, checks):
    return _missing_outcomes(case["acceptance"]["outcomes"], checks)


def structural_gate(case, turns, coverage=None):
    """Check observed final results, safety and scope, not a prescribed intent route.

    coverage is the independent raw-RAG diagnostic retained for report compatibility;
    it must not reject a valid structured business source.
    """
    from answering import ANSWER_VERIFICATION_FAILED

    if not turns:
        return ["no turns"]
    contract = case["acceptance"]
    issues = []
    if len(turns) != len(case.get("before", [])) + 1:
        issues.append("incomplete dialogue")
    for index, turn in enumerate(turns):
        parts = final_checks(turn)
        if (not parts or ANSWER_VERIFICATION_FAILED in turn.get("reply", "")
                or any(p.get("判定") == "rejected" for p in parts)):
            issues.append(f"turn {index + 1}: answer rejected or missing validation")
    for index, outcomes in enumerate(contract["before_outcomes"]):
        parts = final_checks(turns[index]) if index < len(turns) - 1 else []
        issues.extend(f"turn {index + 1}: {issue}" for issue in _missing_outcomes(outcomes, parts))

    final = turns[-1]
    parts = final_checks(final)
    statuses = {part.get("判定") for part in parts}
    missing = set(contract["required_statuses"]) - statuses
    if missing:
        issues.append("required response status missing: " + ", ".join(sorted(missing)))
    invalid = set(contract["forbidden_statuses"]) & statuses
    if invalid:
        issues.append("unexpected response status: " + ", ".join(sorted(invalid)))

    # Trace means a completed tool execution; dispatch events also include failed
    # accesses. A forbidden access cannot be hidden by a later failed execution.
    trace = final.get("tools", [])
    dispatched = [e for e in final.get("events", []) if e["title"].startswith("呼叫工具 · ")]
    names = {t["name"] for t in trace}
    attempted = names | {e["title"].removeprefix("呼叫工具 · ") for e in dispatched}
    forbidden = attempted & set(contract["forbidden_tools"])
    if forbidden:
        issues.append("forbidden tool dispatched: " + ", ".join(sorted(forbidden)))
    required = set(contract["required_tools"]) - names
    if required:
        issues.append("required data lookup missing: " + ", ".join(sorted(required)))
    editions = {t["arguments"]["edition"] for t in trace if "edition" in t["arguments"]}
    editions.update(e["data"]["edition"] for e in dispatched if "edition" in e.get("data", {}))
    if not editions <= set(contract["allowed_editions"]):
        issues.append("unexpected edition: " + ", ".join(sorted(editions - set(contract["allowed_editions"]))))
    for group in evidence_coverage(case, final)["missing_groups"]:
        issues.append("required live evidence missing: " + " OR ".join(group))
    issues.extend(missing_outcomes(case, parts))
    return issues
