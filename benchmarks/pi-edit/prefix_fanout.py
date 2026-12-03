"""Launch three isolated Pi coding tasks and measure native overlap at actual admissions."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import trial
from prefix_overlap import counters
from tool_gaps import edit_case, reference


def cohort(setup, label, attached):
    key = os.environ["LITELLM_MASTER_KEY"]
    base = "http://127.0.0.1:8001"
    before = counters(base, key)
    if "target_rows" not in before:
        raise ValueError("the live cohort requires DS4_PREFIX_OVERLAP=1")
    names = ("flags", "selfupdate", "variant")
    barrier = Barrier(len(names))
    context = reference(setup) if attached else ""

    def task(name):
        with TemporaryDirectory() as directory:
            case = replace(edit_case(name, setup, Path(directory)), reference=context)
            barrier.wait(timeout=30)
            run = trial.one(key, label, "high", case)
            turns = run["turns"]
            return dict(case=name, passed=run["passed"], graded_correct=run.get("graded_correct"),
                        workflow=run.get("workflow"), complete_streams=run.get("complete_streams"),
                        turns=len(turns), first_request_sha256=turns[0]["request_sha256"] if turns else None,
                        tree_sha256=run.get("tree_sha256"), patch_sha256=run.get("patch_sha256"),
                        tool_receipts=[{key: value for key, value in tool.items()
                                        if key in ("name", "error", "test_result", "result_sha256", "after_batch")}
                                       for tool in run.get("tools", [])],
                        turn_receipts=turns, grader_passed_tests=run.get("grader_passed_tests", []),
                        input_rows=sum(t.get("usage", {}).get("prompt_tokens", 0) for t in turns),
                        wall_s=run.get("wall_s"), error=run.get("error", "").split(":")[0])

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        tasks = list(pool.map(task, names))
    after = counters(base, key)
    delta = {k: after[k] - before[k] for k in before}
    all_graded = all(t["passed"] and t["workflow"] and t["complete_streams"] for t in tasks)
    consistent = (delta["requests"] == delta["requests_started"] == sum(t["turns"] for t in tasks)
                  and delta["unrestored_rows"] + delta["prefix_reused_tokens"] == sum(t["input_rows"] for t in tasks))
    return dict(label=label, attached=attached, tasks=tasks, counters=delta,
                complete_graded_cohort=all_graded, admissions_reconciled=consistent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup_repo", type=Path)
    parser.add_argument("instance", help="fresh common prefix marker for this cohort")
    parser.add_argument("--with-reference", action="store_true")
    args = parser.parse_args()
    result = cohort(args.setup_repo, args.instance, args.with_reference)
    print(json.dumps(result), flush=True)
    if not result["complete_graded_cohort"] or not result["admissions_reconciled"]:
        raise SystemExit(1)
