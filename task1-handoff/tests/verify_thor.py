"""Run three known scoring cases on an actual, previously audited THOR scene."""

import argparse
import json
from pathlib import Path

from nav.backends import SmolVLM, Thor
from nav.core import horizontal, run_episode, write_json
from nav.evaluate import report
from nav.strategies.fixed import Strategy as FixedSequence
from nav.tasks import load_eb


class ArrivalWithRetries(FixedSequence):
    def act(self, observation, history, model_client):
        if not history:
            model_client.generate(observation.rgb, "What kind of room is shown?")
            model_client.generate(observation.rgb, "Name one object in this room.")
        return super().act(observation, history, model_client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    source = next(task for task in load_eb() if task["id"] == "eb-base-09")
    evidence = validation["accepted"][source["id"]]
    if not evidence["first_move_blocked"]:
        raise RuntimeError("expected the first FORWARD to be blocked at this audited start")
    model = SmolVLM("cpu", args.model_path)
    env = Thor(source["scene"])
    cases = (
        ("stop-after-arrival", ArrivalWithRetries(["INVALID", "FORWARD", *evidence["verified_actions"]]),
         model, 20),
        ("early-stop", FixedSequence(["STOP"]), None, 20),
        ("step-budget", FixedSequence(evidence["verified_actions"][:-1]), None,
         len(evidence["verified_actions"]) - 1),
    )
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "manifest.json", {"task_ids": [case[0] for case in cases],
                   "validation_scene": source["scene"], "source_task": source["id"],
                   "model_load_seconds": model.load_seconds, "simulator_startup_seconds": env.startup_seconds})
        for label, strategy, backend, steps in cases:
            run_episode(env, backend, strategy, {**source, "id": label}, args.out / label, steps, 20)
        arrived, early, budget = report(args.out)
        assert (arrived["success"], arrived["illegal_outputs"], arrived["blocked_actions"],
                arrived["model_calls"]) == (1, 1, 1, 2), arrived
        assert (early["success"], early["early_stop"]) == (0, 1), early
        assert (budget["termination"], budget["success"], budget["early_stop"]) == ("step_budget", 0, 0), budget
        assert budget["final_distance_m"] <= source["arrival_m"], budget
        rows = [json.loads(line) for line in (args.out / "stop-after-arrival/rounds.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        blocked = next(row for row in rows if row["feedback"] == "blocked")
        assert horizontal(blocked["before_pose"]["position"], blocked["after_pose"]["position"]) < 0.02, blocked
        print("Verified all three real scoring cases", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
