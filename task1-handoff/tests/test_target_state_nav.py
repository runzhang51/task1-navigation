import unittest

from examples.target_state_nav import Evidence, Strategy, Track


def observe(track, frame, point, score, cell):
    evidence = Evidence((100, 120, 150, 170), point, score, frame, (cell, 0))
    track.add(evidence)
    return evidence


class TargetStateTest(unittest.TestCase):
    def setUp(self):
        self.strategy = Strategy()
        self.strategy.reset()

    def test_consistent_new_candidate_replaces_old_target(self):
        old, new = Track(), Track()
        observe(old, 0, (2.0, 0.9, 1.0), 0.07, (0, 0))
        observe(old, 1, (2.0, 0.9, 1.0), 0.07, (0, 1))
        observe(new, 2, (0.0, 0.9, 0.8), 0.12, (0, 0))
        detection = observe(new, 3, (0.0, 0.9, 0.8), 0.13, (1, 0))
        self.strategy.tracks = [old, new]
        self.strategy.active_track = old
        self.strategy.step = 4

        state = self.strategy.select_state("toaster", {id(new): detection})

        self.assertEqual(state.position_3d, new.position)
        self.assertEqual(state.source_frame, 3)
        self.assertIs(self.strategy.active_track, new)
        self.assertTrue(self.strategy.should_stop(state))

    def test_nearby_memory_alone_cannot_stop(self):
        track = Track()
        observe(track, 0, (0.0, 0.9, 0.7), 0.2, (0, 0))
        observe(track, 1, (0.0, 0.9, 0.7), 0.2, (0, 1))
        self.strategy.tracks = [track]
        self.strategy.step = 4

        state = self.strategy.select_state("cup", {})

        self.assertFalse(state.is_visible)
        self.assertFalse(self.strategy.should_stop(state))
        self.assertNotEqual(self.strategy.plan_state(state), "STOP")

    def test_weak_detections_get_support_without_counting_same_view_twice(self):
        track = Track()
        observe(track, 0, (0.0, 0.9, 0.7), 0.018, (0, 0))
        observe(track, 1, (0.0, 0.9, 0.7), 0.018, (0, 0))
        self.assertFalse(track.usable())
        observe(track, 2, (0.0, 0.9, 0.7), 0.018, (0, 1))
        self.assertTrue(track.usable())
        self.assertLess(track.confidence(10), track.confidence(2))
