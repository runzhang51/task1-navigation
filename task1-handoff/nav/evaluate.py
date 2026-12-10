import csv
import json
from collections import Counter
from pathlib import Path

from .core import horizontal, write_json


def recompute(episode):
    task = json.loads((episode / "task.json").read_text(encoding="utf-8"))
    result = json.loads((episode / "result.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (episode / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [call for row in rows for call in row["requests"]]
    if [call["index"] for call in calls] != list(range(1, len(calls) + 1)):
        raise ValueError(f"{episode}: model request sequence is incomplete")
    if result["rounds"] != len(rows) or result["model_calls"] != len(calls):
        raise ValueError(f"{episode}: result counts do not match the trace")
    reason = result["termination"]
    stopped = reason == "stop"
    if stopped != bool(rows and rows[-1]["action"] == "STOP" and rows[-1]["feedback"] == "stopped"):
        raise ValueError(f"{episode}: terminal STOP does not match the trace")
    distance = None
    if rows:
        distance = horizontal(rows[-1]["after_pose"]["position"], task["target"]["position"])
    elif (episode / "initial.json").is_file():
        initial = json.loads((episode / "initial.json").read_text(encoding="utf-8"))
        distance = horizontal(initial["pose"]["position"], task["target"]["position"])
    illegal = sum(row["feedback"] == "illegal" for row in rows)
    blocked = sum(row["feedback"] == "blocked" for row in rows)
    success = stopped and distance <= task["arrival_m"]
    return {
        "task_id": task["id"], "scene": task["scene"], "success": int(success),
        "path_m": sum(horizontal(row["before_pose"]["position"], row["after_pose"]["position"]) for row in rows),
        "illegal_outputs": illegal, "blocked_actions": blocked, "invalid_actions": illegal + blocked,
        "model_calls": len(calls), "early_stop": int(stopped and not success),
        "termination": reason, "rounds": len(rows), "final_distance_m": distance,
    }


def report(run):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = [recompute(run / task_id) for task_id in manifest["task_ids"]]
    with (run / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {name: sum(row[name] for row in rows) for name in (
        "success", "path_m", "illegal_outputs", "blocked_actions", "invalid_actions", "model_calls", "early_stop",
    )}
    write_json(run / "aggregate.json", {
        "tasks": len(rows), "totals": totals, "success_rate": totals["success"] / len(rows),
        "early_stop_rate": totals["early_stop"] / len(rows),
        "mean_path_m": totals["path_m"] / len(rows), "mean_model_calls": totals["model_calls"] / len(rows),
        "terminations": dict(Counter(row["termination"] for row in rows)),
    })
    return rows
