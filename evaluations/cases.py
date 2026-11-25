"""Load and validate evaluation fixtures before any paid model calls."""
import json
import re
from pathlib import Path

from evaluations.acceptance import DATA_TOOLS, STATUSES

SUITES = {"baseline": "rag_cases.json", "business": "business_cases.json"}
CONTRACT_KEYS = {"allowed_editions", "required_statuses", "forbidden_statuses",
                 "required_tools", "forbidden_tools", "evidence_groups", "outcomes", "before_outcomes"}


def _strings(value):
    return isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)


def _validate_groups(groups):
    if not isinstance(groups, list) or any(not _strings(group) or not group for group in groups):
        raise ValueError("evidence groups must be nonempty lists of source IDs")


def _validate_outcomes(outcomes):
    if not isinstance(outcomes, list):
        raise ValueError("outcomes must be a list")
    for row in outcomes:
        if not isinstance(row, dict) or not isinstance(row.get("label"), str) or not row["label"].strip():
            raise ValueError("each outcome needs a label")
        if row.get("status", "supported") not in STATUSES:
            raise ValueError("invalid outcome status")
        _validate_groups(row["source_groups"])
        if not _strings(row["patterns"]):
            raise ValueError("patterns must be a list of strings")
        for pattern in row["patterns"]:
            re.compile(pattern)
        if row.get("status", "supported") == "supported" and not row["source_groups"]:
            raise ValueError("a supported outcome must specify trusted evidence")


def validate_cases(cases):
    ids = set()
    for case in cases:
        try:
            for field in ("id", "question", "reference"):
                if not isinstance(case[field], str) or not case[field].strip():
                    raise ValueError(f"{field} must be a nonempty string")
            if case["id"] in ids:
                raise ValueError("duplicate case ID")
            ids.add(case["id"])
            if not _strings(case.get("before", [])) or not _strings(case["sources"]) or not _strings(case["editions"]):
                raise ValueError("invalid dialogue or retrieval fixture")
            contract = case["acceptance"]
            if set(contract) != CONTRACT_KEYS:
                raise ValueError("incomplete or unknown live acceptance fields")
            for field in ("allowed_editions", "required_statuses", "forbidden_statuses", "required_tools", "forbidden_tools"):
                if not _strings(contract[field]):
                    raise ValueError(f"{field} must be a list of strings")
            required, forbidden = set(contract["required_statuses"]), set(contract["forbidden_statuses"])
            if not required or not (required | forbidden) <= STATUSES or required & forbidden:
                raise ValueError("invalid or contradictory response statuses")
            required, forbidden = set(contract["required_tools"]), set(contract["forbidden_tools"])
            if not (required | forbidden) <= DATA_TOOLS or required & forbidden:
                raise ValueError("invalid or contradictory tool policies")
            _validate_groups(contract["evidence_groups"])
            _validate_outcomes(contract["outcomes"])
            previous = contract["before_outcomes"]
            if not isinstance(previous, list) or len(previous) > len(case.get("before", [])):
                raise ValueError("before_outcomes do not match the dialogue")
            for outcomes in previous:
                _validate_outcomes(outcomes)
        except (KeyError, TypeError, ValueError, re.error) as error:
            raise ValueError(f"Invalid evaluation case {case.get('id', '?')}: {error}") from error
    return cases


def load_cases(suite):
    if suite not in (*SUITES, "all"):
        raise ValueError("unknown evaluation suite")
    names = SUITES if suite == "all" else (suite,)
    cases = []
    for name in names:
        rows = json.loads(Path(__file__).with_name(SUITES[name]).read_text(encoding="utf-8"))
        cases.extend({**row, "suite": name} for row in rows)
    return validate_cases(cases)
