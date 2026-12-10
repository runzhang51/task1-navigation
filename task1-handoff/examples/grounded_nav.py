import json
from collections import Counter, deque
from math import hypot, radians, tan
import re
from statistics import median

import numpy as np


STEP_M = 0.25
FOV_DEG = 100
HEADINGS = ((0, 1), (1, 0), (0, -1), (-1, 0))
ARRIVAL_M = 0.86
MIN_SCORE = 0.025


def forward(cell, heading):
    dx, dz = HEADINGS[heading]
    return cell[0] + dx, cell[1] + dz


def target_phrase(instruction):
    match = re.search(r"navigate to the (.+?) in the room", instruction, re.IGNORECASE)
    phrase = match.group(1) if match else instruction
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", phrase).lower()


def camera_point(depth, box):
    left, top, right, bottom = box
    height, width = depth.shape
    x = (left + right) / 2
    y = (top + bottom) / 2
    half_width = max(1, int((right - left) * 0.2))
    half_height = max(1, int((bottom - top) * 0.2))
    patch = depth[max(0, int(y) - half_height):min(height, int(y) + half_height + 1),
                  max(0, int(x) - half_width):min(width, int(x) + half_width + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not valid.size:
        return None
    z = float(np.median(valid))
    focal = height / (2 * tan(radians(FOV_DEG / 2)))
    return (x - width / 2) * z / focal, z


class Strategy:
    requires_depth = True

    def reset(self):
        self.cell = (0, 0)
        self.heading = 0
        self.blocked = set()
        self.views = {}
        self.visits = Counter({self.cell: 1})
        self.target = None
        self.target_score = 0.0
        self.target_views = set()
        self.target_points = deque(maxlen=3)
        self.detections = {}

    def update_odometry(self, history):
        if not history:
            return
        last = history[-1]
        if last.action == "FORWARD":
            ahead = forward(self.cell, self.heading)
            if last.feedback.status == "blocked":
                self.blocked.add(frozenset((self.cell, ahead)))
            elif last.feedback.status == "ok":
                self.cell = ahead
                self.visits[ahead] += 1
        elif last.feedback.status == "ok" and last.action in {"LEFT", "RIGHT"}:
            turn = 1 if last.action == "RIGHT" else -1
            self.heading = (self.heading + turn) % 4

    def observe_target(self, observation, model_client):
        key = self.cell, self.heading
        if key in self.detections:
            return
        raw = model_client.generate(observation.rgb, target_phrase(observation.instruction))
        self.detections[key] = json.loads(raw)
        for detection in self.detections[key]:
            score = detection["score"]
            if score < MIN_SCORE:
                break
            point = camera_point(observation.depth, detection["box"])
            if point is None:
                continue
            right, ahead = point
            forward_x, forward_z = HEADINGS[self.heading]
            estimate = (
                self.cell[0] * STEP_M + ahead * forward_x + right * forward_z,
                self.cell[1] * STEP_M + ahead * forward_z - right * forward_x,
            )
            if self.target is None or score > self.target_score * 1.35:
                if self.target is None or hypot(
                    estimate[0] - self.target[0], estimate[1] - self.target[1],
                ) > 0.55:
                    self.target, self.target_score = estimate, score
                    self.target_views = {key}
                    self.target_points.clear()
                    self.target_points.append(estimate)
                    return
            if hypot(estimate[0] - self.target[0], estimate[1] - self.target[1]) <= 0.55:
                self.target_views.add(key)
                self.target_points.append(estimate)
                self.target = tuple(median(values) for values in zip(*self.target_points))
                self.target_score = max(score, self.target_score)
                return

    def distance(self, cell):
        return hypot(cell[0] * STEP_M - self.target[0], cell[1] * STEP_M - self.target[1])

    def path_to_target(self):
        initial = self.cell, self.heading
        frontier = deque([(initial, None, 0)])
        seen = {initial}
        while frontier:
            (cell, heading), first, steps = frontier.popleft()
            if self.distance(cell) <= ARRIVAL_M:
                return first or "STOP"
            if steps >= 20:
                continue
            ahead = forward(cell, heading)
            moves = [("LEFT", (cell, (heading - 1) % 4)), ("RIGHT", (cell, (heading + 1) % 4))]
            if frozenset((cell, ahead)) not in self.blocked:
                moves.insert(0, ("FORWARD", (ahead, heading)))
            for action, state in moves:
                if state not in seen:
                    seen.add(state)
                    frontier.append((state, first or action, steps + 1))
        return None

    def explore(self, depth):
        height, width = depth.shape
        lane = depth[height // 2:height * 3 // 4, width * 2 // 5:width * 3 // 5]
        valid = lane[np.isfinite(lane) & (lane > 0)]
        self.views[self.cell, self.heading] = float(np.quantile(valid, 0.25)) if valid.size else 0
        if self.cell == (0, 0) and any((self.cell, heading) not in self.views for heading in range(4)):
            return "RIGHT"
        ahead = forward(self.cell, self.heading)
        if (self.views[self.cell, self.heading] > 0.45 and self.visits[ahead] == 0
                and frozenset((self.cell, ahead)) not in self.blocked):
            return "FORWARD"
        for turn, action in ((1, "RIGHT"), (-1, "LEFT")):
            if (self.cell, (self.heading + turn) % 4) not in self.views:
                return action
        options = [
            heading for heading in range(4)
            if frozenset((self.cell, forward(self.cell, heading))) not in self.blocked
        ]
        if not options:
            return "RIGHT"
        best = max(options, key=lambda heading: (
            -self.visits[forward(self.cell, heading)], self.views.get((self.cell, heading), 0),
            heading == self.heading,
        ))
        if best == self.heading:
            return "FORWARD"
        return "LEFT" if (best - self.heading) % 4 == 3 else "RIGHT"

    def act(self, observation, history, model_client):
        if observation.depth is None:
            raise ValueError("grounded_nav requires a depth camera")
        self.update_odometry(history)
        self.observe_target(observation, model_client)
        if self.target is not None:
            action = self.path_to_target()
            if action == "STOP" and len(self.target_views) < 2:
                return self.explore(observation.depth)
            if action:
                return action
        return self.explore(observation.depth)

    def diagnostics(self):
        return {
            "estimated_target_distance_m": self.distance(self.cell) if self.target is not None else None,
            "target_view_count": len(self.target_views),
            "target_score": self.target_score,
        }
