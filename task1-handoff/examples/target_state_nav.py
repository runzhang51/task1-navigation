from collections import deque
from dataclasses import dataclass, field
import json
from math import dist, hypot, radians, tan
from statistics import median

import numpy as np

from examples.feedback_nav import Strategy as FeedbackStrategy
from examples.grounded_nav import ARRIVAL_M, FOV_DEG, HEADINGS, STEP_M, camera_point, target_phrase


MATCH_RADIUS_M = 0.48
MIN_OBSERVATION_SCORE = 0.015
NORMAL_SCORE = 0.025
STOP_DISTANCE_M = 0.86
SENSOR_HEIGHT_M = 1.575
MAX_UNSEEN_STEPS = 14


@dataclass(frozen=True)
class Evidence:
    box: tuple
    position: tuple
    score: float
    frame: int
    view: tuple


@dataclass
class Track:
    observations: deque = field(default_factory=lambda: deque(maxlen=5))
    misses: int = 0
    setbacks: int = 0

    def add(self, evidence):
        if self.observations and self.observations[-1].view == evidence.view:
            self.observations.pop()
        self.observations.append(evidence)
        self.misses = 0

    @property
    def latest(self):
        return self.observations[-1]

    @property
    def position(self):
        return tuple(median(axis) for axis in zip(*(item.position for item in self.observations)))

    @property
    def support(self):
        return len({item.view for item in self.observations})

    def confidence(self, frame):
        recent = [item.score for item in list(self.observations)[-3:]]
        strength = 0.65 * max(recent) + 0.35 * median(recent)
        age = max(0, frame - self.latest.frame)
        return (strength * (1 + 0.16 * (self.support - 1))
                / ((1 + 0.07 * age) * (1 + 0.5 * self.misses + 0.35 * self.setbacks)))

    def usable(self):
        return self.support >= 2 or self.latest.score >= NORMAL_SCORE


@dataclass(frozen=True)
class TargetState:
    name: str
    bbox: tuple
    position_3d: tuple
    confidence: float
    last_seen: int
    source_frame: int
    is_visible: bool
    uncertain: bool
    views: int
    measured_distance_m: float | None

    def distance(self, cell):
        x, _, z = self.position_3d
        return hypot(x - cell[0] * STEP_M, z - cell[1] * STEP_M)


class Strategy(FeedbackStrategy):
    def reset(self):
        super().reset()
        self.target_state = None
        self.cache = {}
        self.recent_views = deque(maxlen=6)
        self.last_query = -10
        self.query_reason = None
        self.phase = "search"
        self.loop_detected = False

    def evidence(self, depth, proposal, view, frame):
        box = tuple(proposal["box"])
        right_ahead = camera_point(depth, box)
        if right_ahead is None:
            return None
        right, ahead = right_ahead
        height = depth.shape[0]
        focal = height / (2 * tan(radians(FOV_DEG / 2)))
        vertical = (height / 2 - (box[1] + box[3]) / 2) * ahead / focal
        fx, fz = HEADINGS[self.heading]
        position = (self.cell[0] * STEP_M + fx * ahead + fz * right,
                    SENSOR_HEIGHT_M + vertical,
                    self.cell[1] * STEP_M + fz * ahead - fx * right)
        return Evidence(box, position, proposal["score"], frame, view)

    def likely_in_view(self, depth, position):
        x, y, z = position
        dx, dz = x - self.cell[0] * STEP_M, z - self.cell[1] * STEP_M
        fx, fz = HEADINGS[self.heading]
        ahead = dx * fx + dz * fz
        if ahead <= 0.1:
            return False
        height, width = depth.shape
        focal = height / (2 * tan(radians(FOV_DEG / 2)))
        col = int(width / 2 + focal * (dx * fz - dz * fx) / ahead)
        row = int(height / 2 + focal * (SENSOR_HEIGHT_M - y) / ahead)
        if not (8 <= col < width - 8 and 8 <= row < height - 8):
            return False
        return float(np.median(depth[row-3:row+4, col-3:col+4])) + 0.22 >= ahead

    def observe(self, observation, history, model_client, view, name):
        if view not in self.scanned:
            self.scanned.add(view)
            self.map.update(observation.depth, self.cell, self.heading)
        self.query_reason = None
        frame = self.step - 1
        state = self.target_state
        near = state is not None and state.distance(self.cell) <= 1.30
        blocked = bool(history and history[-1].feedback.status == "blocked")
        signature = observation.rgb.resize((24, 24)).tobytes()
        cached = self.cache.get(view)
        if cached is not None and cached[1] == signature:
            self.query_reason = "cached_view"
            checked_frame, _, proposals = cached
        else:
            steady = (state is not None and state.views >= 2 and not state.uncertain
                      and history and history[-1].action == "FORWARD"
                      and history[-1].feedback.status == "ok" and frame - self.last_query < 2)
            remaining_calls = model_client.limit - model_client.total
            if remaining_calls == 0 or (remaining_calls == 1 and state is not None and not near):
                self.query_reason = "reserve_stop_check"
                return {}
            if steady and not (near or blocked or self.loop_detected):
                self.query_reason = "short_movement"
                return {}
            self.query_reason = ("stop_check" if near else "replan" if blocked or self.loop_detected
                                 else "search" if state is None else "update_track")
            proposals = json.loads(model_client.generate(observation.rgb, name))
            checked_frame = frame
            self.last_query = frame
            self.cache[view] = (checked_frame, signature, proposals)

        matches = {}
        for proposal in proposals:
            if proposal["score"] < MIN_OBSERVATION_SCORE:
                continue
            evidence = self.evidence(observation.depth, proposal, view, checked_frame)
            if evidence is None:
                continue
            track = min(self.tracks, key=lambda item: dist(item.position, evidence.position), default=None)
            if track is None or dist(track.position, evidence.position) > MATCH_RADIUS_M:
                track = Track()
                self.tracks.append(track)
            key = id(track)
            if key in matches:
                continue
            if not any(previous.view == view for previous in track.observations):
                track.add(evidence)
            matches[key] = evidence
        active = self.active_track
        if (active is not None and checked_frame == frame and id(active) not in matches
                and self.likely_in_view(observation.depth, active.position)):
            active.misses += 1
        return matches

    def select_state(self, name, matches):
        frame = self.step - 1
        tracks = [track for track in self.tracks if track.usable()
                  and frame - track.latest.frame <= MAX_UNSEEN_STEPS]
        best = max(tracks, key=lambda track: track.confidence(frame), default=None)
        active = self.active_track
        if active is not None and any(track is active for track in tracks) and active is not best:
            competing = (
                best.support >= 2 and id(best) in matches
                and (active.misses >= 2 or active.setbacks >= 2 or
                     best.confidence(frame) > active.confidence(frame) * 1.35)
            )
            if not competing and active.misses < 3 and active.setbacks < 3:
                best = active
        self.active_track = best
        if best is None:
            return None
        evidence = matches.get(id(best))
        visible = evidence is not None
        if evidence is None:
            evidence = best.latest
        # Publish the same position to the planner, stop check, and logs. An
        # observation refreshes the geometry while median fusion filters outliers.
        position = best.position
        direct = None
        if visible:
            x, _, z = evidence.position
            direct = hypot(x - self.cell[0] * STEP_M, z - self.cell[1] * STEP_M)
        conflict = any(track is not best and track.support >= 2 and id(track) in matches
                       and track.confidence(frame) > best.confidence(frame) * 1.15 for track in tracks)
        uncertain = (best.support < 2 or best.misses > 0 or conflict or
                     (visible and dist(position, evidence.position) > 0.30))
        return TargetState(name, evidence.box, position, best.confidence(frame), best.latest.frame,
                           evidence.frame, visible, uncertain, best.support, direct)

    def should_stop(self, state):
        return (state.is_visible and not state.uncertain and state.confidence >= 0.026
                and state.distance(self.cell) <= STOP_DISTANCE_M
                and state.measured_distance_m <= 1.0)

    def plan_state(self, state):
        best_frontier = None
        best_position = None
        near = state is not None and state.distance(self.cell) <= ARRIVAL_M
        for (cell, heading), first, cost in self.reachable_actions():
            if not first:
                continue
            novel = (cell, heading) not in self.cache
            if best_frontier is None and novel and (not self.loop_detected or cell != self.cell):
                best_frontier = first
            if state is None:
                if best_frontier:
                    return best_frontier
                continue
            distance = state.distance(cell)
            if not near and distance <= ARRIVAL_M:
                return first
            if near and novel and distance <= 1.15:
                x, _, z = state.position_3d
                forward_x, forward_z = HEADINGS[heading]
                ahead = (x - cell[0] * STEP_M) * forward_x + (z - cell[1] * STEP_M) * forward_z
                if ahead >= distance * 0.68:
                    return first
                if best_position is None and cell != self.cell:
                    best_position = first
            if cost > (12 if near else 70):
                break
        return best_position or best_frontier or "RIGHT"

    def act(self, observation, history, model_client):
        if observation.depth is None:
            raise ValueError("target_state_nav requires a depth camera")
        self.step += 1
        self.record_feedback(history)
        view = self.cell, self.heading
        self.recent_views.append(view)
        self.loop_detected = len(self.recent_views) >= 5 and len(set(self.recent_views)) <= 3
        if self.loop_detected and self.active_track is not None:
            self.active_track.setbacks += 1
        name = target_phrase(observation.instruction)
        matches = self.observe(observation, history, model_client, view, name)
        self.target_state = state = self.select_state(name, matches)
        if self.step == 1:
            self.initial_scan = state is None
        if self.initial_scan and self.step < 4 and (state is None or state.confidence < 0.09):
            self.phase = "search"
            self.active_track = None
            return "RIGHT"
        if state is not None and self.should_stop(state):
            self.phase = "confirmed_stop"
            return "STOP"
        if self.loop_detected:
            self.phase = "replan"
            return self.plan_state(None)
        self.phase = ("search" if state is None else "verify" if state.distance(self.cell) <= ARRIVAL_M
                      else "approach")
        return self.plan_state(state)

    def diagnostics(self):
        state = self.target_state
        return {
            "phase": self.phase,
            "query_reason": self.query_reason,
            "loop_detected": self.loop_detected,
            "candidate_count": len(self.tracks),
            "target_state": vars(state) if state else None,
            "planner_distance_m": state.distance(self.cell) if state else None,
        }
