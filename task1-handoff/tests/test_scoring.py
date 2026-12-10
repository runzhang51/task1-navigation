import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from nav.core import parse_action, run_episode
from nav.evaluate import recompute


class ScriptedEnvironment:
    def reset(self, task):
        self.z = 0.0
        self.calls = []
        return self.event()

    def event(self, success=True):
        return SimpleNamespace(frame=np.zeros((2, 2, 3), dtype=np.uint8), metadata={
            "agent": {"position": {"x": 0, "y": 0, "z": self.z},
                      "rotation": {"y": 0}, "cameraHorizon": 0},
            "lastActionSuccess": success,
        })

    def step(self, action):
        self.calls.append(action)
        if action == "FORWARD":
            self.z += 0.25
        return self.event(action != "RIGHT")


class ScriptedModel:
    def generate(self, image, prompt):
        return prompt


class ScriptedStrategy:
    def __init__(self, rounds):
        self.rounds = rounds

    def reset(self):
        self.remaining = iter(self.rounds)

    def act(self, observation, history, model_client):
        if len(history) > 4:
            raise AssertionError("strategy sees too many history items")
        raw = None
        for request in next(self.remaining):
            raw = model_client.generate(observation.rgb, request)
        return raw


class MetricsTest(unittest.TestCase):
    def test_action_accepts_only_one_token_with_optional_period(self):
        self.assertEqual(parse_action(" STOP.\n"), "STOP")
        for raw in ("STOP..", "stop", "STOP FORWARD", "Stop now.", "invalid", 0):
            self.assertIsNone(parse_action(raw))

    def check_episode(self, strategy_rounds, step_limit=20, call_limit=20):
        task = {"id": "fixture", "scene": "synthetic", "instruction": "walk",
                "target": {"position": {"x": 0, "z": 1.25}}, "arrival_m": 1}
        env = ScriptedEnvironment()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode"
            run_episode(env, ScriptedModel(), ScriptedStrategy(strategy_rounds), task, path, step_limit, call_limit)
            metrics = recompute(path)
            rows = [json.loads(line) for line in (path / "rounds.jsonl").read_text().splitlines()]
        return metrics, env.calls, rows

    def test_arrival_requires_stop_and_keeps_all_requests(self):
        scores, actions, rows = self.check_episode([
            ["planner notes", "no action"], ["RIGHT"], ["FORWARD"], ["STOP"], ["FORWARD"],
        ])
        self.assertEqual(actions, ["RIGHT", "FORWARD"])
        self.assertEqual(rows[0]["requests"][0]["raw_output"], "planner notes")
        self.assertEqual(scores, {
            "task_id": "fixture", "scene": "synthetic", "success": 1, "path_m": 0.25,
            "illegal_outputs": 1, "blocked_actions": 1, "invalid_actions": 2, "model_calls": 5,
            "early_stop": 0, "termination": "stop", "rounds": 4, "final_distance_m": 1.0,
        })

    def test_premature_stop(self):
        scores, actions, _ = self.check_episode([["STOP"]])
        self.assertEqual(actions, [])
        self.assertEqual((scores["success"], scores["early_stop"], scores["termination"]), (0, 1, "stop"))

    def test_budget_at_arrival(self):
        for calls, reason in [(5, "step_budget"), (1, "call_budget")]:
            with self.subTest(reason=reason):
                scores, _, _ = self.check_episode([["FORWARD"]], step_limit=1, call_limit=calls)
                self.assertEqual((scores["success"], scores["early_stop"], scores["termination"]), (0, 0, reason))

    def test_stop_after_passing_target_and_leaving(self):
        scores, _, _ = self.check_episode([["FORWARD"]] * 10 + [["STOP"]])
        self.assertEqual((scores["success"], scores["early_stop"], scores["path_m"]), (0, 1, 2.5))

    def test_denied_retry_does_not_count_or_move(self):
        scores, actions, rows = self.check_episode([["planning", "FORWARD"]], call_limit=1)
        self.assertEqual((scores["termination"], scores["model_calls"], actions), ("call_budget", 1, []))
        self.assertEqual(len(rows[0]["requests"]), 1)
