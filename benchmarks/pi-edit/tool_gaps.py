"""Measure Pi's natural tool-return gaps on isolated Go edits using the live engine."""

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import trial

HERE = Path(__file__).resolve().parent
SETUP_REV = "d36fc683e06b688275d9b4b101a0fa7dd9914b3d"
CAP = 32768
DELAY_NS = 200_000_000
CONTEXT = 524288
DEFAULT_MAX_TOKENS = 4096


def git(setup, *args):
    return subprocess.check_output(["git", "-C", str(setup), *args], text=True)


def source(setup, path):
    return git(setup, "show", f"{SETUP_REV}:{path}")


def reference(setup):
    # Supply repository context once per conversation, at a fixed position on every POST.
    parts = []
    for subtree in ("model-cli/cmd", "model-cli/internal"):
        paths = git(setup, "ls-tree", "-r", "--name-only", SETUP_REV, subtree).splitlines()
        for path in paths:
            if path.endswith(".go") and not any(
                path.startswith(f"model-cli/internal/{package}/") for package in ("compose", "opencode", "selfupdate")
            ):
                parts.append(f"\nFile {path}\n{source(setup, path)}")
    for path in ("README.md", "model-cli/README.md", "BENCHMARKS.md"):
        parts.append(f"\nFile {path}\n{source(setup, path)}")
    return "Project source supplied for context:\n" + "".join(parts) + "\nEnd of project context.\n\n"


def edit_case(name, setup, work):
    if name == "flags":
        return trial.EditCase()
    native = "selfupdate" if name == "selfupdate" else "opencode"
    implementation = f"{name}.go"
    for filename in (implementation, f"{name}_test.go"):
        (work / filename).write_text(source(setup, f"model-cli/internal/{native}/{filename}"))
    module = "selfupdatetask" if name == "selfupdate" else "model-cli"
    (work / "go.mod").write_text(f"module {module}\n\ngo 1.23\n")
    if name == "variant":
        # The standalone fixture needs only the original ExpandHome helper from config.
        config = source(setup, "model-cli/internal/config/config.go")
        expand = config[config.index("func ExpandHome("):config.index("// ModelsDir")]
        helper = work / "internal/config"
        helper.mkdir(parents=True)
        (helper / "home.go").write_text('package config\nimport ("fmt"; "os"; "strings")\n' + expand)
    (work / "regression_test.go").write_bytes((HERE / "gap-cases" / f"{name}-public.go.txt").read_bytes())
    instruction, test = {
        "selfupdate": (
            "Fix isGoRunPath in the self-update package. Match cleaned paths inside the temporary directory "
            "and real go-build directories (go-build followed by hexadecimal digits as a whole directory component). "
            "Ordinary installed binaries should continue to support updates, even if their names resemble build paths.",
            "TestTemporaryPaths",
        ),
        "variant": (
            "Fix SetModelVariant so changing or removing a model's reasoning variant preserves existing "
            "JSON state, including unknown values, nested structures and large integers. Keep atomic writes.",
            "TestRetainedState",
        ),
    }[name]
    return trial.EditCase(
        fixture=work, hidden=HERE / "gap-cases" / f"{name}-hidden.go.txt",
        implementation=implementation, test_name=test, module=module,
        instruction=instruction + " Inspect the implementation, run the failing tests, fix it, "
        "run the tests again and report the result. Leave the supplied tests intact.",
    )


def transitions(turns):
    pairs = []
    for i, old in enumerate(turns):
        if old.get("finish") != "tool_calls":
            continue
        new = turns[i + 1] if i + 1 < len(turns) else {}
        record = dict(producer=old["turn"], consumer=new.get("turn"), measured=False,
                      consumer_complete=bool(new.get("done")))
        pairs.append(record)
        if not old.get("done") or not old.get("usage"):
            record["reason"] = "incomplete producer"
            continue
        if not new:
            record["reason"] = "no next request"
            continue
        if not old.get("emitted_tool_ids") or sorted(old["emitted_tool_ids"]) != sorted(new.get("returned_tool_ids", [])):
            record["reason"] = "tool IDs do not match"
            continue
        if old.get("done_flushed_ns") is None or new.get("request_received_ns") is None:
            record["reason"] = "missing proxy timestamps"
            continue
        gap = new["request_received_ns"] - old["done_flushed_ns"]
        first = new.get("first_event_ns")
        if gap < 0 or (first is not None and first < new["request_received_ns"]):
            record["reason"] = "out of order proxy timestamps"
            continue
        usage = old["usage"]
        # API completion usage counts the terminating EOS. Its KV is never committed.
        generated = usage["completion_tokens"] - 1
        history = usage["prompt_tokens"] + generated
        below_limit = usage["completion_tokens"] < min(old.get("max_tokens") or DEFAULT_MAX_TOKENS, CONTEXT - usage["prompt_tokens"])
        record.update(measured=True, history_tokens=history, generated_kv_tokens=generated,
                      below_generation_limit=below_limit, length_above_cap=history > CAP,
                      at_least_512_committed=generated >= 512, gap_ms=gap / 1e6,
                      next_first_event_ms=(first - new["request_received_ns"]) / 1e6 if first is not None else None,
                      gap_after_grace_ms=max(0, gap - DELAY_NS) / 1e6)
    return pairs


def measurement(run):
    pairs = transitions(run["turns"])
    complete = sum(p["measured"] and p["consumer_complete"] and p["next_first_event_ms"] is not None for p in pairs)
    return dict(transitions=pairs, complete_pairs=complete, all_pairs_complete=bool(pairs) and complete == len(pairs),
                measurement_valid=bool(run["passed"] and run.get("workflow") and complete))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["flags", "selfupdate", "variant"])
    parser.add_argument("--setup-repo", required=True, type=Path)
    parser.add_argument("--with-reference", action="store_true")
    parser.add_argument("--cold-build-cache", action="store_true", help="start the agent with an empty Go build cache")
    parser.add_argument("--instance", required=True, help="distinct session ID; reuse for a paired replay")
    parser.add_argument("--save-requests", type=Path, help="write request bodies to a new private directory for replay")
    args = parser.parse_args()
    if args.save_requests is not None:
        args.save_requests.mkdir(mode=0o700)
    with TemporaryDirectory() as directory:
        case = replace(edit_case(args.case, args.setup_repo, Path(directory)), cold_build_cache=args.cold_build_cache,
                       capture_directory=args.save_requests)
        if args.with_reference:
            case = replace(case, reference=reference(args.setup_repo))
        run = trial.one(os.environ["LITELLM_MASTER_KEY"], args.instance, "high", case)
        result = dict(case=args.case, cold_build_cache=args.cold_build_cache, reference_bytes=len(case.reference.encode()),
                      reference_sha256=hashlib.sha256(case.reference.encode()).hexdigest(),
                      setup_revision=SETUP_REV, trial=run, **measurement(run))
        print(json.dumps(result), flush=True)
        if not result["measurement_valid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
