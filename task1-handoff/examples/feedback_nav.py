from collections import Counter, deque
from dataclasses import dataclass, field
import heapq
from itertools import count
import json
from math import hypot, radians, tan
from statistics import median

import numpy as np

from examples.grounded_nav import (
    ARRIVAL_M, FOV_DEG, HEADINGS, MIN_SCORE, STEP_M, Strategy as GroundedStrategy,
    camera_point, forward, target_phrase,
)


STANDING_CAMERA_HEIGHT_M = 1.575
TRACK_RADIUS_M = 0.55
COLLISION_RADIUS_M = 0.18


@dataclass
class TargetTrack:
    points: deque = field(default_factory=lambda: deque(maxlen=3))
    views: set = field(default_factory=set)
    peak: float = 0.0
    last_seen: int = 0
    setbacks: int = 0

    @property
    def position(self):
        return tuple(median(axis) for axis in zip(*self.points))

    def add(self, point, view, score, step):
        self.points.append(point)
        self.views.add(view)
        self.peak = max(self.peak, score)
        self.last_seen = step

    def priority(self, step):
        support = 1 + 0.20 * min(len(self.views) - 1, 4)
        age = 1 + 0.04 * (step - self.last_seen)
        return self.peak * support / (age * (1 + 0.45 * self.setbacks))


class LocalMap:
    def __init__(self):
        self.free = set()
        self.obstacles = set()

    def update(self, depth, cell, heading):
        height, width = depth.shape
        focal = height / (2 * tan(radians(FOV_DEG / 2)))
        rows, columns = np.mgrid[1:height:4, 1:width:4]
        ahead = depth[rows, columns]
        valid = np.isfinite(ahead) & (ahead > 0.08) & (ahead < 7)
        ahead, rows, columns = ahead[valid], rows[valid], columns[valid]
        right = (columns - width / 2) * ahead / focal
        elevation = STANDING_CAMERA_HEIGHT_M - (rows - height / 2) * ahead / focal
        fx, fz = HEADINGS[heading]
        x = cell[0] * STEP_M + fx * ahead + fz * right
        z = cell[1] * STEP_M + fz * ahead - fx * right

        floor = np.abs(elevation) < 0.11
        floor_cells, density = np.unique(
            np.rint(np.column_stack((x[floor], z[floor])) / STEP_M).astype(int),
            axis=0, return_counts=True,
        )
        self.free.update(map(tuple, floor_cells[density >= 2]))

        surfaces = (elevation > 0.15) & (elevation < 1.75)
        points = np.column_stack((x[surfaces], z[surfaces]))
        centers = np.rint(points / STEP_M).astype(int)
        for offset in ((0, 0), *HEADINGS, (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbors = centers + offset
            close = np.linalg.norm(points - neighbors * STEP_M, axis=1) < COLLISION_RADIUS_M
            cells, density = np.unique(neighbors[close], axis=0, return_counts=True)
            self.obstacles.update(map(tuple, cells[density >= 3]))


class Strategy(GroundedStrategy):
    def reset(self):
        self.cell = (0, 0)
        self.heading = 0
        self.blocked = set()
        self.visits = Counter({self.cell: 1})
        self.map = LocalMap()
        self.tracks = []
        self.active_track = None
        self.step = 0
        self.traversed = set()
        self.scanned = set()
        self.initial_scan = False

    def record_feedback(self, history):
        before = self.cell
        self.update_odometry(history)
        if self.cell != before:
            self.traversed.add(frozenset((before, self.cell)))
        if history and history[-1].feedback.status == "blocked" and self.active_track is not None:
            self.active_track.setbacks += 1

    def observe_candidates(self, observation, model_client, view):
        if view in self.scanned:
            return
        self.scanned.add(view)
        self.map.update(observation.depth, self.cell, self.heading)
        raw = model_client.generate(observation.rgb, target_phrase(observation.instruction))
        for rank, detection in enumerate(json.loads(raw)):
            score = detection["score"] / (1 + 0.25 * rank)
            if score < MIN_SCORE:
                continue
            point = camera_point(observation.depth, detection["box"])
            if point is None:
                continue
            right, ahead = point
            fx, fz = HEADINGS[self.heading]
            estimate = (self.cell[0] * STEP_M + fx * ahead + fz * right,
                        self.cell[1] * STEP_M + fz * ahead - fx * right)
            nearby = [
                track for track in self.tracks
                if hypot(track.position[0] - estimate[0], track.position[1] - estimate[1]) <= TRACK_RADIUS_M
            ]
            if nearby:
                track = min(nearby, key=lambda t: hypot(t.position[0] - estimate[0], t.position[1] - estimate[1]))
            else:
                track = TargetTrack()
                self.tracks.append(track)
            if view not in track.views:
                track.add(estimate, view, score, self.step)

    def reachable_actions(self):
        order = count()
        initial = self.cell, self.heading
        frontier = [(0.0, next(order), initial, None)]
        seen = set()
        while frontier:
            cost, _, state, first = heapq.heappop(frontier)
            if state in seen:
                continue
            seen.add(state)
            cell, heading = state
            yield state, first, cost
            for action, turn in (("LEFT", -1), ("RIGHT", 1)):
                rotated = cell, (heading + turn) % len(HEADINGS)
                heapq.heappush(frontier, (cost + 1, next(order), rotated, first or action))
            ahead = forward(cell, heading)
            if max(abs(ahead[0] - self.cell[0]), abs(ahead[1] - self.cell[1])) > 16:
                continue
            edge = frozenset((cell, ahead))
            if edge in self.blocked or (edge not in self.traversed and ahead in self.map.obstacles):
                continue
            unobserved_cost = 0 if ahead in self.map.free or edge in self.traversed else 2.5
            travel_cost = 1 + unobserved_cost + min(self.visits[ahead], 4) * 0.15
            heapq.heappush(frontier, (cost + travel_cost, next(order), (ahead, heading), first or "FORWARD"))

    def plan(self, tracks):
        best_exploration = None
        paths = {}
        for (cell, heading), first, cost in self.reachable_actions():
            if first and best_exploration is None and (cell, heading) not in self.scanned:
                best_exploration = first
            for index, track in enumerate(tracks):
                if index in paths:
                    continue
                x, z = track.position
                if hypot(cell[0] * STEP_M - x, cell[1] * STEP_M - z) <= ARRIVAL_M:
                    if first or len(track.views) >= 2:
                        paths[index] = (first or "STOP", track)
            if 0 in paths:
                return paths[0]
            if best_exploration is not None and (not tracks or cost > 70):
                break
        if paths:
            return paths[min(paths)]
        return best_exploration or "RIGHT", None

    def act(self, observation, history, model_client):
        if observation.depth is None:
            raise ValueError("feedback_nav requires a depth camera")
        self.step += 1
        self.record_feedback(history)
        self.observe_candidates(observation, model_client, (self.cell, self.heading))
        tracks = sorted(self.tracks, key=lambda track: track.priority(self.step), reverse=True)
        active = self.active_track
        if active is not None and active.setbacks < 2 and self.step - active.last_seen <= 15:
            # Detours can hide a valid target. Keep following a feasible route until
            # repeated setbacks or stale observations warrant trying another candidate.
            tracks = [active, *(track for track in tracks if track is not active)]
        tracks = tracks[:3]
        if self.step == 1:
            self.initial_scan = not tracks
        if self.initial_scan and self.step < 4 and (not tracks or tracks[0].peak < 0.09):
            self.active_track = None
            return "RIGHT"
        action, self.active_track = self.plan(tracks)
        return action

    def diagnostics(self):
        track = self.active_track
        distance = None
        if track is not None:
            x, z = track.position
            distance = hypot(x - self.cell[0] * STEP_M, z - self.cell[1] * STEP_M)
        return {
            "estimated_target_distance_m": distance,
            "target_view_count": len(track.views) if track else 0,
            "target_score": track.peak if track else 0,
            "estimated_target_position_m": track.position if track else None,
            "candidate_count": len(self.tracks),
            "mapped_floor_cells": len(self.map.free),
            "mapped_obstacles": len(self.map.obstacles),
        }
