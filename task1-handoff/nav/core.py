import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep

from PIL import Image
from numpy import ndarray


ACTIONS = {"FORWARD", "LEFT", "RIGHT", "STOP"}


def parse_action(raw):
    if not isinstance(raw, str):
        return None
    action = raw.strip().removesuffix(".")
    return action if action in ACTIONS else None


@dataclass(frozen=True)
class Feedback:
    status: str


@dataclass(frozen=True)
class Observation:
    instruction: str
    rgb: Image.Image
    feedback: Feedback | None
    depth: ndarray | None = None


@dataclass(frozen=True)
class Decision:
    action: str | None
    feedback: Feedback


def pose(event):
    agent = event.metadata["agent"]
    return {
        "position": dict(agent["position"]), "yaw": agent["rotation"]["y"],
        "horizon": agent["cameraHorizon"],
    }


def horizontal(a, b):
    return math.hypot(a["x"] - b["x"], a["z"] - b["z"])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class CallBudgetExceeded(RuntimeError):
    pass


class ModelClient:
    def __init__(self, backend, limit, directory):
        self.backend = backend
        self.limit = limit
        self.directory = directory
        self.total = 0
        self.denied = False
        self.requests = []

    def generate(self, image, prompt):
        if self.total >= self.limit:
            self.denied = True
            raise CallBudgetExceeded("model call budget exhausted")
        if self.backend is None:
            raise RuntimeError("strategy requested a model but --model none was selected")
        path = f"frames/request-{self.total + 1:04d}.png"
        image.save(self.directory / path)
        request = {"index": self.total + 1, "image": path, "prompt": prompt}
        self.total += 1
        self.requests.append(request)
        started = perf_counter()
        try:
            request["raw_output"] = self.backend.generate(image, prompt)
            return request["raw_output"]
        except Exception as exc:
            request["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            request["seconds"] = perf_counter() - started


def _perform_round(env, event, task, strategy, history, client, before_rgb):
    feedback = history[-1].feedback if history else None
    depth = getattr(event, "depth_frame", None)
    observation = Observation(task["instruction"], before_rgb.copy(), feedback, depth)
    row = {"strategy_output": None, "action": None, "simulator_seconds": None}
    reason = None
    try:
        raw = strategy.act(observation, tuple(history), client)
        diagnostics = getattr(strategy, "diagnostics", None)
        if diagnostics is not None:
            row["strategy_diagnostics"] = diagnostics()
        if raw is not None and not isinstance(raw, str):
            row["strategy_output_type"] = type(raw).__name__
        row["strategy_output"] = raw if isinstance(raw, (str, type(None))) else repr(raw)
        action = parse_action(raw)
        if client.denied:
            status, reason = "call_budget", "call_budget"
        elif action is None:
            status = "illegal"
        elif action == "STOP":
            row["action"] = action
            status, reason = "stopped", "stop"
        else:
            row["action"] = action
            started = perf_counter()
            try:
                event = env.step(action)
            finally:
                row["simulator_seconds"] = perf_counter() - started
            row["simulator_success"] = bool(event.metadata["lastActionSuccess"])
            row["simulator_error"] = event.metadata.get("errorMessage", "")
            status = "ok" if row["simulator_success"] else "blocked"
    except CallBudgetExceeded:
        status, reason = "call_budget", "call_budget"
    except Exception as exc:
        status, reason = "error", "runtime_error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["feedback"] = status
    return row, event, reason


def run_episode(env, model, strategy, task, directory, step_limit, call_limit, *, step_delay=0.0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "frames").mkdir()
    write_json(directory / "task.json", task)
    client = ModelClient(model, call_limit, directory)
    history = deque(maxlen=4)
    reason, error = None, None
    started = perf_counter()
    reset_seconds = None
    rounds = 0
    with (directory / "rounds.jsonl").open("w", encoding="utf-8") as log:
        try:
            strategy.reset()
            reset_started = perf_counter()
            event = env.reset(task)
            reset_seconds = perf_counter() - reset_started
            initial = pose(event)
            image = Image.fromarray(event.frame).convert("RGB")
            before_path = "frames/0000.png"
            image.save(directory / before_path)
            write_json(directory / "initial.json", {"pose": initial, "frame": before_path})
            if step_delay:
                print(f"{task['id']} ready", flush=True)
                sleep(step_delay)
            for index in range(1, step_limit + 1):
                round_started = perf_counter()
                before_pose = pose(event)
                client.requests = []
                row, event, reason = _perform_round(env, event, task, strategy, history, client, image)
                after_path = f"frames/{index:04d}.png"
                image = Image.fromarray(event.frame).convert("RGB")
                image.save(directory / after_path)
                row.update(
                    round=index, before_frame=before_path, after_frame=after_path,
                    before_pose=before_pose, after_pose=pose(event),
                    requests=client.requests, model_calls_total=client.total,
                    round_seconds=perf_counter() - round_started,
                )
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                rounds = index
                history.append(Decision(row["action"], Feedback(row["feedback"])))
                before_path = after_path
                if step_delay:
                    print(f"{index:02d} {row['action'] or '-'} {row['feedback']}", flush=True)
                    sleep(step_delay)
                if reason is None and client.backend is not None and client.total >= call_limit:
                    reason = "call_budget"
                if reason is not None:
                    error = row.get("error")
                    break
        except Exception as exc:
            reason, error = "runtime_error", f"{type(exc).__name__}: {exc}"
    result = {
        "termination": reason or "step_budget", "rounds": rounds, "step_limit": step_limit,
        "call_limit": call_limit, "model_calls": client.total, "error": error,
        "reset_seconds": reset_seconds, "elapsed_seconds": perf_counter() - started,
    }
    write_json(directory / "result.json", result)
    return result
