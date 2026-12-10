import argparse
from collections import deque
from copy import deepcopy
from pathlib import Path

from .backends import BUILD, Thor
from .core import horizontal, pose, write_json
from .tasks import load_eb


GRID = 0.25
POSITION_TOLERANCE = 0.02
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
CATEGORIES = ("blocked", "hidden", "visible_far", "normal_arrival")


def yaw_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


def matches_start(actual, requested):
    return (horizontal(actual["position"], requested["position"]) <= POSITION_TOLERANCE
            and abs(actual["position"]["y"] - requested["position"]["y"]) <= POSITION_TOLERANCE
            and yaw_difference(actual["yaw"], requested["yaw"]) <= 0.1
            and yaw_difference(actual["horizon"], requested["horizon"]) <= 0.1)


def occupancy(start, positions):
    cells = {(0, 0)}
    for point in positions:
        dx, dz = point["x"] - start["x"], point["z"] - start["z"]
        x, z = round(dx / GRID), round(dz / GRID)
        if abs(dx - x * GRID) <= POSITION_TOLERANCE and abs(dz - z * GRID) <= POSITION_TOLERANCE:
            cells.add((x, z))
    return cells


def plan(task, initial, cells, blocked_edges, step_limit):
    start = initial["position"]
    queue = deque([((0, 0, round(initial["yaw"] / 90) % 4), [])])
    seen = {queue[0][0]}
    while queue:
        (x, z, yaw), route = queue.popleft()
        position = {"x": start["x"] + x * GRID, "z": start["z"] + z * GRID}
        if horizontal(position, task["target"]["position"]) <= task["arrival_m"] - POSITION_TOLERANCE:
            return route
        if len(route) >= step_limit - 1:
            continue
        dx, dz = DIRECTIONS[yaw]
        for action, state in (("FORWARD", (x + dx, z + dz, yaw)),
                              ("LEFT", (x, z, (yaw - 1) % 4)), ("RIGHT", (x, z, (yaw + 1) % 4))):
            edge = (x, z, yaw, action)
            if state[:2] in cells and state not in seen and edge not in blocked_edges:
                seen.add(state)
                queue.append((state, route + [edge]))


def audit(env, task, step_limit):
    event = env.reset(task)
    initial = pose(event)
    if not matches_start(initial, task["start"]):
        raise ValueError(f"requested start not recovered: {initial}")
    target_ids = task["target"]["object_ids"]
    target_ids = {target_ids} if isinstance(target_ids, str) else set(target_ids)
    targets = [obj for obj in event.metadata["objects"] if obj["objectId"] in target_ids]
    if not targets:
        raise ValueError("EB target object ID is absent in the scene")
    visible = any(obj["visible"] for obj in targets)
    start_distance = horizontal(initial["position"], task["target"]["position"])
    if start_distance <= task["arrival_m"]:
        raise ValueError("EB start is already in the arrival region")
    positions = env.controller.step(action="GetReachablePositions", raise_for_failure=True).metadata["actionReturn"]
    cells = occupancy(initial["position"], positions)
    first_move_blocked = not env.step("FORWARD").metadata["lastActionSuccess"]
    rejected_edges = {(0, 0, round(initial["yaw"] / 90) % 4, "FORWARD")} if first_move_blocked else set()
    for _ in range(12):
        route = plan(task, initial, cells, rejected_edges, step_limit)
        if route is None:
            break
        event = env.reset(task)
        if not matches_start(pose(event), initial):
            raise ValueError("start is inconsistent across resets")
        for edge in route:
            event = env.step(edge[-1])
            if not event.metadata["lastActionSuccess"]:
                rejected_edges.add(edge)
                break
        else:
            final_pose = pose(event)
            distance = horizontal(final_pose["position"], task["target"]["position"])
            if distance <= task["arrival_m"]:
                return {"actual_start": initial, "actual_arrival": final_pose,
                        "start_distance_m": start_distance, "arrival_distance_m": distance,
                        "target_visible_at_start": visible, "first_move_blocked": first_move_blocked,
                        "verified_actions": [edge[-1] for edge in route] + ["STOP"]}
            break
    raise ValueError(f"no verified route within {step_limit} decisions")


def select_splits(env, accepted, step_limit):
    category_rule = {
        "blocked": lambda e: e["first_move_blocked"],
        "hidden": lambda e: not e["target_visible_at_start"],
        "visible_far": lambda e: e["target_visible_at_start"] and e["start_distance_m"] >= 1.75,
        "normal_arrival": lambda e: e["target_visible_at_start"] and not e["first_move_blocked"],
    }
    dev, variants = [], {}
    remaining = list(accepted)
    for category in CATEGORIES:
        matching = [(task, task, evidence) for task, evidence in remaining if category_rule[category](evidence)][:2]
        if category == "hidden" and len(matching) < 2:
            used_scenes = {task["scene"] for task, _, _ in matching}
            for original, _ in remaining:
                if original["scene"] in used_scenes:
                    continue
                variant = deepcopy(original)
                variant["id"] += "-reverse-view"
                variant["start"]["yaw"] = (original["start"]["yaw"] + 180) % 360
                variant["source"]["development_yaw_offset_degrees"] = 180
                try:
                    evidence = audit(env, variant, step_limit)
                except ValueError:
                    continue
                if category_rule[category](evidence) and not evidence["first_move_blocked"]:
                    matching.append((original, variant, evidence))
                    variants[variant["id"]] = evidence
                    if len(matching) == 2:
                        break
        if len(matching) < 2:
            raise RuntimeError(f"fewer than two validated development cases for {category}")
        selected_scenes = {original["scene"] for original, _, _ in matching}
        dev.extend({**task, "development_case": category} for _, task, _ in matching)
        remaining = [(task, evidence) for task, evidence in remaining if task["scene"] not in selected_scenes]
    scene_groups = {}
    for task, _ in remaining:
        scene_group = int(task["scene"].removeprefix("FloorPlan")) // 100
        scene_groups.setdefault(scene_group, []).append(task)
    formal = [task for group in scene_groups.values() for task in group[:8]]
    if len(formal) != 24 or len({task["scene"] for task in dev + formal}) != 32:
        raise RuntimeError("need 32 distinct validated scenes")
    return dev, formal, variants


def main():
    parser = argparse.ArgumentParser(description="Verify original EB starts and actual arrival paths before freezing splits")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = load_eb()
    env = Thor(tasks[0]["scene"])
    accepted, rejected, variants = [], [], {}
    try:
        for task in tasks:
            try:
                evidence = audit(env, task, args.steps)
            except ValueError as exc:
                rejected.append({"id": task["id"], "error": str(exc)})
                print(task["id"], exc, flush=True)
                continue
            accepted.append((task, evidence))
            print(task["id"], len(evidence["verified_actions"]), evidence["first_move_blocked"],
                  evidence["target_visible_at_start"], flush=True)
        dev, formal, variants = select_splits(env, accepted, args.steps)
    finally:
        env.close()
        write_json(args.out / "validation.json", {"build": BUILD, "step_limit": args.steps,
                   "accepted": {**{task["id"]: evidence for task, evidence in accepted}, **variants},
                   "rejected": rejected})
    for split, cases in (("development", dev), ("formal", formal)):
        write_json(args.out / f"{split}.json", {"split": split, "step_limit": args.steps,
                   "call_limit": 20, "tasks": cases})


if __name__ == "__main__":
    main()
