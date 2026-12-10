import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import re
import sys
from pathlib import Path
from time import perf_counter

from .backends import BUILD, MODEL_ID, MODEL_REVISION, ROOT, SmolVLM, Thor
from .core import run_episode, write_json
from .evaluate import report
from .grounding import OwlViT
from .replay import write_replay
from .tasks import load_eb


def load_strategy(spec):
    if spec in {"fixed", "c"}:
        module = importlib.import_module(f".strategies.{spec}", __package__)
    else:
        path = Path(spec).resolve(strict=True)
        module_spec = importlib.util.spec_from_file_location("nav_user_strategy", path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        module_spec.loader.exec_module(module)
    return module.Strategy(), Path(module.__file__).resolve()


def metadata(args, tasks, strategy_path, env, model):
    sources = sorted((ROOT / "nav").rglob("*.py"))
    return {
        "task_ids": [task["id"] for task in tasks], "strategy": args.strategy,
        "task_manifest": args.tasks.as_posix() if args.tasks else "EB base cache",
        "task_file_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest() if args.tasks else None,
        "step_limit": args.steps, "call_limit": args.calls,
        "step_delay_seconds": args.step_delay,
        "sources_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sources},
        "strategy_sha256": hashlib.sha256(strategy_path.read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "ai2thor": {"package": importlib.metadata.version("ai2thor"), "build": BUILD,
                    "render_depth": env.render_depth,
                    "platform": env.platform, "startup_seconds": env.startup_seconds},
        "model": None if model is None else {
            "id": OwlViT.model_id if args.model == "owlvit" else MODEL_ID,
            "revision": OwlViT.revision if args.model == "owlvit" else MODEL_REVISION,
            "device": args.device,
            "weights_sha256": model.weights_sha256,
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "load_seconds": model.load_seconds,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Run and rescore EB-Navigation episodes")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--tasks", type=Path)
    run.add_argument("--task", help="ID of a single task")
    run.add_argument("--strategy", default="c")
    run.add_argument("--model", choices=("smolvlm", "owlvit", "none"), default="smolvlm")
    run.add_argument("--model-path", type=Path)
    run.add_argument("--device", default="cpu")
    run.add_argument("--steps", default=20, type=int)
    run.add_argument("--calls", default=20, type=int)
    run.add_argument("--step-delay", default=0.0, type=float,
                     help="seconds to hold the initial view and each completed round for a live demo")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--teammate-reproduction", type=Path,
                     help="the example manifest reproduced by a teammate on a clean environment")
    score = commands.add_parser("score")
    score.add_argument("run", type=Path)
    replay = commands.add_parser("replay", help="create a paused HTML viewer from an episode")
    replay.add_argument("episode", type=Path, help="directory containing task.json and rounds.jsonl")
    replay.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        for row in report(args.run):
            print(json.dumps(row, ensure_ascii=False))
        return
    if args.command == "replay":
        print(write_replay(args.episode, args.out).resolve())
        return
    if args.steps <= 0 or args.calls < 0:
        parser.error("--steps must be positive and --calls must be nonnegative")
    if not math.isfinite(args.step_delay) or args.step_delay < 0:
        parser.error("--step-delay must be a finite, nonnegative number")
    if not args.tasks and not args.task:
        parser.error("select one --task or provide a task manifest with --tasks")
    source = json.loads(args.tasks.read_text(encoding="utf-8")) if args.tasks else {"tasks": load_eb()}
    tasks = [task for task in source["tasks"] if args.task is None or task["id"] == args.task]
    if (not tasks or len({t["id"] for t in tasks}) != len(tasks)
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+", task["id"]) for task in tasks)):
        parser.error("task selection must contain distinct task IDs")
    if source.get("split") == "formal" and args.task is None:
        if not args.teammate_reproduction or not args.teammate_reproduction.is_file():
            parser.error("formal batch runs require evidence of the clean-environment teammate reproduction")
        if (args.steps, args.calls) != (source["step_limit"], source["call_limit"]):
            parser.error("formal batch budgets must match the frozen task manifest")
        if len(tasks) != 24 or len({task["scene"] for task in tasks}) != 24:
            parser.error("formal batch must contain 24 distinct scenes")
    strategy, strategy_path = load_strategy(args.strategy)
    args.out.mkdir(parents=True, exist_ok=False)
    setup_started = perf_counter()
    stage = "simulator_startup"
    try:
        env = Thor(tasks[0]["scene"], render_depth=getattr(strategy, "requires_depth", False))
        try:
            stage = "model_startup"
            backend = {"smolvlm": SmolVLM, "owlvit": OwlViT}.get(args.model)
            model = backend(args.device, args.model_path) if backend else None
            stage = "run"
            manifest = metadata(args, tasks, strategy_path, env, model)
            if args.teammate_reproduction:
                manifest["teammate_reproduction_sha256"] = hashlib.sha256(args.teammate_reproduction.read_bytes()).hexdigest()
            write_json(args.out / "manifest.json", manifest)
            failures = []
            for task in tasks:
                result = run_episode(env, model, strategy, task, args.out / task["id"], args.steps, args.calls,
                                     step_delay=args.step_delay)
                print(task["id"], result["termination"], flush=True)
                if result["termination"] == "runtime_error":
                    failures.append(task["id"])
            report(args.out)
            if failures:
                print(f"Runtime errors for {', '.join(failures)}. See {args.out / 'summary.csv'}.", file=sys.stderr)
                return 1
        finally:
            env.close()
    except Exception as exc:
        write_json(args.out / "run-error.json", {"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                   "seconds_since_start": perf_counter() - setup_started})
        raise


if __name__ == "__main__":
    sys.exit(main())
