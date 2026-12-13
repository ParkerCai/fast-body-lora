"""Run from the project root with python -m unittest discover -s tests."""
import unittest

import numpy as np

from scripts.pose_stabilization import Motion, PoseStabilizer, depth_gaps


class StabilizationTests(unittest.TestCase):
    def setUp(self):
        self.joints = np.zeros((70, 3), np.float32)
        self.pose = np.zeros(204, np.float32)
        self.shape = np.zeros(45, np.float32)
        self.clear = np.zeros(8, np.float32)
        self.hidden = self.clear.copy()
        self.hidden[:2] = 0.34  # right elbow and wrist

    def test_occluded_snap_and_sustained_motion(self):
        state = Motion()
        state.step(0., self.joints, self.pose, self.shape, self.clear)
        self.joints[[41, 62], 0] = 0.22
        self.pose[[36, 46]] = 0.7
        first, _ = state.step(1 / 30, self.joints, self.pose, self.shape, self.hidden)
        self.assertTrue(0 < first[36] < first[46] < 0.7)
        for i in range(2, 31):
            result, _ = state.step(i / 30, self.joints, self.pose, self.shape, self.hidden)
        self.assertAlmostEqual(float(result[36]), 0.7, places=2)
        self.assertLess(first[36], result[36])

    def test_wraparound_and_time_discontinuities(self):
        state = Motion()
        self.pose[4] = np.pi - 0.02
        state.step(0., self.joints, self.pose, self.shape, self.clear)
        self.pose[4] = -np.pi + 0.02
        result, _ = state.step(1 / 30, self.joints, self.pose, self.shape, self.clear)
        self.assertGreater(abs(result[4]), 3.)
        for time, value in [(0., 0.8), (0.6, 0.15)]:
            self.pose[36] = value
            result, _ = state.step(time, self.joints, self.pose, self.shape, self.hidden)
            np.testing.assert_array_equal(result, self.pose)

    def test_elapsed_time(self):
        def response(hz):
            state = Motion()
            state.step(0., self.joints, self.pose, self.shape, self.clear)
            next_pose = self.pose.copy()
            next_pose[36] = 0.7
            for i in range(1, hz // 10 + 1):
                out, _ = state.step(i / hz, self.joints, next_pose, self.shape, self.hidden)
            return out[36]

        self.assertAlmostEqual(float(response(30)), float(response(60)), delta=0.04)

    def test_depth_uses_all_people(self):
        joints = np.zeros((2, 70, 3), np.float32)
        vertices = np.zeros((2, 12, 3), np.float32)
        translation = np.float32([[0, 0, 2], [0, 0, 2.4]])
        gaps = depth_gaps(joints, vertices, translation)
        np.testing.assert_allclose(gaps[0], 0., atol=1e-6)
        np.testing.assert_allclose(gaps[1], 0.4, atol=1e-6)

    def test_tracks_follow_ids_and_reset_after_absence(self):
        video = PoseStabilizer()

        def update(t, ids, angles):
            n = len(ids)
            poses = np.zeros((n, 204), np.float32)
            poses[:, 36] = angles
            before = poses.copy()
            filtered, _ = video.update(
                t, ids, np.zeros((n, 70, 3), np.float32), np.zeros((n, 12, 3), np.float32),
                np.tile(np.float32([0., 0., 3.]), (n, 1)), poses, np.zeros((n, 45), np.float32),
            )
            np.testing.assert_array_equal(poses, before)
            return filtered[:, 36]

        update(0., [12, 25], [0., 1.])
        reversed_ids = update(1 / 30, [25, 12], [0.5, 0.5])
        self.assertTrue(reversed_ids[0] > 0.5 > reversed_ids[1])
        update(2 / 30, [12], [0.1])
        returned = update(3 / 30, [12, 25], [0.1, 0.])
        self.assertEqual(returned[1], 0.)
        video.reset()
        self.assertEqual(update(4 / 30, [12], [1.])[0], 1.)
        with self.assertRaises(ValueError):
            update(5 / 30, [12, 12], [0., 0.])


if __name__ == "__main__":
    unittest.main()
