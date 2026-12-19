"""Online pose references (horizon.reference, horizon/reference.h)."""
import types
import unittest

import numpy as np

from horizon import reference, viz

DT = .01


def rotation_angle(q):
    """Angle [0, pi] of the rotation q (x, y, z, w)."""
    return 2*np.arctan2(np.linalg.norm(q[:3]), abs(q[3]))


def relative(q, p):
    """q * p^-1 for (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = -p[0], -p[1], -p[2], p[3]
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2,
                     w1*w2 - x1*x2 - y1*y2 - z1*z2])


def about_z(angle):
    return np.array([0., 0., np.sin(angle/2), np.cos(angle/2)])


class FakeGizmo:
    def __init__(self, position, wxyz=(1., 0., 0., 0.)):
        self.position, self.wxyz = np.asarray(position, float), np.asarray(wxyz, float)


class ReferenceTest(unittest.TestCase):

    def test_static_goal_is_reached_within_the_limits(self):
        goal = (np.array([.4, -.2, .1]), about_z(2.))
        ref = reference.Reference(lambda t: goal, dt=DT, start=np.zeros(3), speed=.3,
                                  acceleration=.5, angular_speed=1., angular_acceleration=2.)
        positions, quaternions = [ref.position], [ref.quaternion]
        for _ in range(400):
            p, q = ref.step()
            positions.append(p), quaternions.append(q)
        v = np.diff(np.array(positions), axis=0)/DT
        w = np.array([rotation_angle(relative(b, a)) for a, b in zip(quaternions, quaternions[1:])])/DT
        self.assertLessEqual(np.linalg.norm(v, axis=1).max(), .3 + 1e-9)
        self.assertLessEqual(np.linalg.norm(np.diff(v, axis=0), axis=1).max(), .5*DT + 1e-9)
        self.assertLessEqual(w.max(), 1. + 1e-9)
        np.testing.assert_array_equal(ref.position, goal[0])
        self.assertLess(rotation_angle(relative(ref.quaternion, goal[1])), 1e-12)
        np.testing.assert_array_equal(ref.velocity, 0.)

    def test_preview_column_one_is_the_next_step(self):
        gizmo = FakeGizmo([.5, 0., .2], wxyz=(np.cos(.5), 0., 0., np.sin(.5)))  # 1 rad about z
        ref = reference.Reference(viz.GizmoSource(gizmo, rotations=True), dt=DT, start=np.zeros(3))
        for _ in range(10):
            ref.step()
        positions, quaternions = ref.preview(25)
        self.assertEqual(positions.shape, (3, 26))
        self.assertEqual(quaternions.shape, (4, 26))
        np.testing.assert_array_equal(positions[:, 0], ref.position)
        p, q = ref.step()
        np.testing.assert_array_equal(positions[:, 1], p)
        np.testing.assert_array_equal(quaternions[:, 1], q)
        # The gizmo's wxyz became (x, y, z, w): the reference turns about +z.
        self.assertGreater(ref.angular_velocity[2], 0.)

    def test_timed_sources_are_previewed_along_their_future(self):
        circle = lambda t: np.array([np.cos(t), np.sin(t), 0.])
        ref = reference.Reference(reference.TimedSource(circle), dt=DT, start=circle(0.),
                                  speed=2., acceleration=10.)
        positions, _ = ref.preview(30)
        stepped = [ref.position] + [ref.step()[0] for _ in range(30)]
        np.testing.assert_array_equal(positions, np.array(stepped).T)
        # A moving goal is chased as if it would stop: at speed v the lag
        # settles near the braking distance v^2 / (2 a) (+ one tick).
        for _ in range(300):
            ref.step()
        self.assertLess(np.linalg.norm(ref.position - circle(ref.t)), 1.**2/(2*10.) + 1.*DT)

    def test_workspace_and_anti_windup(self):
        ref = reference.Reference(lambda t: np.array([5., 0., 0.]), dt=DT, start=np.zeros(3), speed=1.,
                                  acceleration=4., workspace=reference.Ball(np.zeros(3), 1.), max_lag=.1)
        np.testing.assert_allclose(ref.goal()[0], [1., 0., 0.])
        for _ in range(200):  # the robot does not move
            ref.step(actual=np.zeros(3))
            self.assertLessEqual(np.linalg.norm(ref.position), .1 + 1e-12)
        box = reference.Box(-np.ones(3), np.ones(3))
        np.testing.assert_array_equal(box(np.array([2., -3., .5])), [1., -1., .5])

    def test_limits_can_change_online(self):
        ref = reference.Reference(lambda t: np.ones(3), dt=DT, start=np.zeros(3))
        ref.set_limits(speed=.1)
        self.assertEqual(ref.limits.speed, .1)
        with self.assertRaises(ValueError):
            ref.set_limits(acceleration=0.)


class TargetReferenceTest(unittest.TestCase):
    """The lessons 12/13 target: exact circle, or the gizmo through the generator."""

    def setUp(self):
        from horizon.examples.native import mpc
        self.mpc = mpc

    def options(self, interactive, max_lag=None):
        return types.SimpleNamespace(interactive=interactive, target_speed=.3, target_acceleration=.5,
                                     target_max_lag=max_lag)

    def test_circle_is_exact(self):
        tool0 = np.array([.5, 0., .8])
        targets = self.mpc.TargetReference(tool0, 20, .02, self.options(False))
        circle = self.mpc.circle_reference(tool0, tool0 + targets.CENTER, .15, 4., 2.)
        np.testing.assert_array_equal(targets(1.)[:, 3], circle(1. + 3*.02))

    def test_gizmo_jump_is_approached_smoothly(self):
        tool0 = np.array([.5, 0., .8])
        gizmo = np.array([.9, .2, .5])
        viewer = types.SimpleNamespace(gizmo_position=lambda: gizmo)
        targets = self.mpc.TargetReference(tool0, 20, .02, self.options(True), viewer)
        first = targets(0., tool0)
        np.testing.assert_array_equal(first[:, 0], tool0)
        path = [first[:, 0]] + [targets(0., None)[:, 0] for _ in range(300)]
        v = np.diff(np.array(path), axis=0)/.02
        self.assertLessEqual(np.linalg.norm(v, axis=1).max(), .3 + 1e-9)
        self.assertLessEqual(np.linalg.norm(np.diff(v, axis=0), axis=1).max(), .5*.02 + 1e-9)
        np.testing.assert_array_equal(path[-1], gizmo)


if __name__ == "__main__":
    unittest.main()
