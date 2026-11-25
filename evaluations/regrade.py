"""Re-evaluate recorded trials against the current deterministic contract, without API calls."""
import argparse
import json
from pathlib import Path

from evaluations.acceptance import CONTRACT_VERSION, evidence_coverage, structural_gate
from evaluations.cases import load_cases


def regrade(report):
    cases = {c["id"]: c for c in load_cases("all")}
    rows = []
    for old in report["cases"]:
        case = cases.get(old["case"])
        turns = old.get("turns", [])
        if not case:
            raise ValueError("Unknown case: " + old["case"])
        expected = [*case.get("before", []), case["question"]]
        actual = [turn["question"] for turn in turns]
        if old.get("player") != case.get("player", "A") or actual != expected[:len(actual)]:
            raise ValueError("Recorded question/player differs from current fixture: " + old["case"])
        if old.get("execution_error"):
            issues = ["recorded execution error: " + old["execution_error"]]
        else:
            issues = structural_gate(case, turns)
        rows.append({"case": case["id"], "trial": old["trial"], "old_gate_issues": old["gate_issues"],
                     "gate_issues": issues, "live_evidence": evidence_coverage(case, turns[-1]) if turns else None})
    return {"evaluation_contract_version": CONTRACT_VERSION, "source_run": report["run"],
            "source_complete": report["complete"], "expected_trials": report["expected_trials"],
            "completed_trials": len(rows), "semantic_review": "not_run", "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() == args.report.resolve():
        parser.error("請保留原始報告，另指定 --out")
    try:
        result = regrade(json.loads(args.report.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    rows = result["cases"]
    for row in rows:
        print(f"{row['case']} trial {row['trial']}: "
              + ("PASS" if not row["gate_issues"] else "; ".join(row["gate_issues"])))
    print("原始結構通過", sum(not r["old_gate_issues"] for r in rows), "/", len(rows))
    print("新版結構重評", sum(not r["gate_issues"] for r in rows), "/", len(rows))
    print("僅重評歷史紀錄，不是新實機結果；語意驗收尚未執行。")
    if not result["source_complete"]:
        print("原始報告未完成，不可當成全套測試成績。")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["source_complete"] or any(r["gate_issues"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
