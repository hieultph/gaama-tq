"""Checkpointed paper A-Mem runner for MemoryArena tasks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MEMBENCH = _HERE.parent
_REPO_ROOT = _HERE.parents[3]
sys.path.insert(0, str(_HERE))
from amem_backend import (  # noqa: E402
    AMEM_DEFAULT_ENCODER,
    AMEM_DEFAULT_EVO_THRESHOLD,
    AMEM_DEFAULT_K,
    AMEM_MODULE_PATH,
    AMEM_PAPER_ROOT,
    AMEM_SOURCE,
    AMEM_SOURCE_PATH,
)

_MEM0_DIR = _MEMBENCH / "mem0_validation"
sys.path.insert(0, str(_MEM0_DIR))
from mem0_backend import UsageMeter  # noqa: E402

TASKS = {
    "group_travel": {
        "subdir": "group_travel",
        "eval_module": "group_travel_eval",
        "amem_module": "group_travel_amem",
        "class_name": "GroupTravelAmemEval",
        "data_file": "group_travel_planner.jsonl",
        "title": "Group Travel",
    },
    "progressive_search": {
        "subdir": "progressive_search",
        "eval_module": "progressive_search_eval",
        "amem_module": "progressive_search_amem",
        "class_name": "ProgressiveSearchAmemEval",
        "data_file": "progressive_search.jsonl",
        "title": "Progressive Search",
    },
}


class _Tee:
    def __init__(self, *streams):
        self.streams = streams
        self.lock = threading.Lock()

    def write(self, data):
        with self.lock:
            for stream in self.streams:
                try:
                    stream.write(data)
                except UnicodeEncodeError:
                    safe = data.encode("ascii", errors="backslashreplace").decode("ascii")
                    stream.write(safe)
        return len(data)

    def flush(self):
        with self.lock:
            for stream in self.streams:
                stream.flush()

    def isatty(self):
        return False


def _git_head(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo}", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _source_hash(obj) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()


def _load_windows_user_api_key() -> None:
    """Refresh a user-level key when Codex predates the environment update."""
    if os.environ.get("OPENAI_API_KEY") or os.name != "nt":
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, "OPENAI_API_KEY")
        if value:
            os.environ["OPENAI_API_KEY"] = value
    except (FileNotFoundError, OSError):
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper A-Mem MemoryArena evaluator")
    parser.add_argument("--task", default="group_travel", choices=list(TASKS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--k", type=int, default=AMEM_DEFAULT_K)
    parser.add_argument("--evo-threshold", type=int, default=AMEM_DEFAULT_EVO_THRESHOLD)
    parser.add_argument("--eval-model", default="gpt-4o-mini")
    parser.add_argument("--amem-model", default="gpt-4o-mini")
    parser.add_argument("--encoder", default=AMEM_DEFAULT_ENCODER)
    parser.add_argument("--config", default="stock", choices=["stock"])
    parser.add_argument("--memory", default="on", choices=["on", "off"])
    parser.add_argument("--data")
    parser.add_argument("--output", default="amem")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--no-meter", dest="meter", action="store_false")
    parser.add_argument("--log-file")
    parser.set_defaults(meter=True)
    args = parser.parse_args()

    log_handle = None
    if args.log_file:
        log_path = Path(args.log_file).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.__stdout__, log_handle)
        sys.stderr = _Tee(sys.__stderr__, log_handle)
    else:
        log_path = None

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    _load_windows_user_api_key()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not visible to this process")

    spec = TASKS[args.task]
    task_dir = _MEMBENCH / spec["subdir"]
    sys.path.insert(0, str(task_dir))
    eval_module = importlib.import_module(spec["eval_module"])
    amem_task_module = importlib.import_module(spec["amem_module"])
    evaluator_class = getattr(amem_task_module, spec["class_name"])

    data_path = Path(args.data) if args.data else task_dir / "data" / spec["data_file"]
    dataset = eval_module.load_dataset(data_path)
    if args.limit is not None:
        dataset = dataset[:args.limit]

    output_dir = task_dir / "data" / "results" / args.output
    checkpoint = output_dir / "checkpoint.jsonl"
    if args.fresh and checkpoint.exists():
        checkpoint.unlink()
        print(f"--fresh: removed {checkpoint}", flush=True)
    resumed = checkpoint.exists()

    evaluator = evaluator_class(
        eval_model=args.eval_model,
        amem_llm_model=args.amem_model,
        encoder=args.encoder,
        k=args.k,
        evo_threshold=args.evo_threshold,
        memory_enabled=args.memory == "on",
        max_workers=args.workers,
        output_dir=output_dir,
    )

    paper_commit = _git_head(AMEM_PAPER_ROOT)
    packaged_root = _REPO_ROOT / "third_party" / "amem"
    packaged_commit = _git_head(packaged_root) if packaged_root.exists() else "not-cloned"
    if args.task == "group_travel":
        prompt_hashes = {
            "base_context": _source_hash(eval_module._format_base_context),
            "daily_plans": _source_hash(eval_module._format_daily_plans),
            "judge": _source_hash(eval_module._score_itinerary),
            "judge_parser": _source_hash(eval_module._parse_llm_json_reward),
        }
    else:
        prompt_hashes = {
            "strip_citations": _source_hash(eval_module._strip_citations),
            "judge": _source_hash(eval_module._score_answer),
            "judge_parser": _source_hash(eval_module._parse_llm_json_reward),
        }

    print("=" * 78, flush=True)
    print(f"A-Mem MemoryArena validation - {spec['title']}", flush=True)
    print(f"  entries={len(dataset)} workers={args.workers} k={args.k} memory={args.memory}", flush=True)
    print(f"  encoder={args.encoder} evo_threshold={args.evo_threshold}", flush=True)
    print(f"  answer/judge={args.eval_model} temp=0; A-Mem LLM={args.amem_model} temp=0", flush=True)
    print(f"  A-Mem source={AMEM_SOURCE}@{paper_commit}", flush=True)
    print(f"  resolved module={AMEM_SOURCE_PATH}", flush=True)
    print(f"  output={output_dir}", flush=True)
    if log_path:
        print(f"  full log={log_path}", flush=True)
    print("=" * 78, flush=True)

    meter = None
    started = time.time()
    if args.meter:
        meter = UsageMeter().__enter__()
    try:
        results = evaluator.run(dataset)
    finally:
        if meter is not None:
            meter.__exit__(None, None, None)
    elapsed = time.time() - started

    if results:
        eval_module.compute_summary(results)

    usage = meter.summary() if meter is not None else {"note": "meter disabled"}
    if isinstance(usage, dict):
        usage["note"] = "OpenAI chat usage = A-Mem metadata/evolution + answer + judge; embeddings are local."
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")

    manifest = [
        f"# A-Mem run manifest - {args.task}",
        "",
        f"- timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"- source: {AMEM_SOURCE}",
        f"- paper source commit: {paper_commit}",
        f"- resolved module: {AMEM_MODULE_PATH}",
        f"- newer packaged source inspected: agiresearch/A-mem@{packaged_commit}",
        "- source decision: paper repository used because packaged add_note omits the paper's metadata-analysis call",
        "- upstream compatibility repair: injected missing `re` module used by memory_layer.py metadata parser",
        f"- answer/judge model: {args.eval_model}, temperature=0",
        f"- A-Mem metadata/evolution model: {args.amem_model}, temperature forced to 0",
        f"- encoder: {args.encoder} (local)",
        f"- k: {args.k}",
        f"- evo_threshold: {args.evo_threshold}",
        f"- max_memory_words: {evaluator.max_memory_words} (hard post-format cap)",
        f"- workers: {args.workers}",
        f"- memory retrieval: {args.memory}",
        f"- dataset: {data_path.resolve()} (entries={len(dataset)})",
        f"- result rows: {len(results)}",
        f"- prompt/judge source hashes: {json.dumps(prompt_hashes, sort_keys=True)}",
        f"- prompt/judge provenance: imported directly from {spec['subdir']}/{spec['eval_module']}.py",
        f"- resumed from checkpoint: {resumed}",
        f"- wall-clock this process: {elapsed:.1f}s",
        f"- usage this process: {json.dumps(usage, sort_keys=True)}",
        f"- full log: {log_path or 'not requested'}",
    ]
    (output_dir / "MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (output_dir / "prompt_parity.json").write_text(
        json.dumps(prompt_hashes, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Wrote {len(results)} rows, manifest, usage, and prompt hashes to {output_dir}", flush=True)
    if log_handle is not None:
        log_handle.flush()


if __name__ == "__main__":
    main()
