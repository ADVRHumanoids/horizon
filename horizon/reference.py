"""Online pose references with bounded speed and acceleration.

A raw goal (a Viser gizmo, a function of time, a teleoperation device) can
jump; a controller tracking it would need unbounded forces. ``Reference``
filters it through the C++ generator (horizon/reference.h): the reference
moves towards the goal with bounded linear and angular speed and
acceleration, lands on a static goal exactly, and previews the next nodes for
a receding horizon. Quaternions are (x, y, z, w), as in ``framePose``::

    ref = reference.Reference(viz.GizmoSource(gizmo), dt=dt, speed=.3, acceleration=.5,
                              start=tool_pose, workspace=reference.Ball(shoulder, .9))
    positions, quaternions = ref.preview(nodes=n)   # 3 x n+1, 4 x n+1
    ref.step(actual=robot_tool_pose)                # once per tick

A source is any callable ``source(t)`` returning a position (3,) or a
``(position, quaternion)`` pair. Sources that know their future (functions
of time) are previewed exactly; others (a gizmo) are assumed to stay put.
"""
from dataclasses import dataclass

import numpy as np

from horizon.solvers import pyilqr

IDENTITY = np.array([0., 0., 0., 1.])


@dataclass
class Ball:
    """Goals are clamped into a ball (e.g. the arm's reach)."""
    center: np.ndarray
    radius: float

    def __call__(self, point):
        return np.asarray(pyilqr.clampToBall(point, np.asarray(self.center, float), self.radius))


@dataclass
class Box:
    """Goals are clamped into an axis-aligned box."""
    lower: np.ndarray
    upper: np.ndarray

    def __call__(self, point):
        return np.asarray(pyilqr.clampToBox(point, np.asarray(self.lower, float),
                                            np.asarray(self.upper, float)))


class TimedSource:
    """A goal given as a function of time: position, or (position, quaternion).
    Its future is known, so the horizon preview follows it."""
    exact_preview = True

    def __init__(self, function):
        self._function = function

    def __call__(self, t):
        return self._function(t)


def _pose(goal):
    if isinstance(goal, tuple):
        position, quaternion = goal
        return np.asarray(position, float).reshape(3), np.asarray(quaternion, float).reshape(4)
    return np.asarray(goal, float).reshape(3), None


class Reference:
    """A pose reference following ``source`` with bounded speed and
    acceleration (linear [m/s, m/s^2] and angular [rad/s, rad/s^2]).

    start: initial pose, position or (position, quaternion); it starts at rest.
    workspace: a goal clamp (``Ball``, ``Box`` or any point -> point callable).
    max_lag, max_angle: anti-windup. Given the actual pose (``step(actual=)``),
        the goal is clamped within these of it, so the reference stops chasing
        a goal the robot cannot reach, still within its limits. None (lag)
        disables it.
    If the source gives positions only, the orientation holds at its start.
    """

    def __init__(self, source, *, dt, start, speed=.3, acceleration=.5, angular_speed=1.,
                 angular_acceleration=2., workspace=None, max_lag=None, max_angle=np.pi):
        self.source, self.dt, self.workspace = source, float(dt), workspace
        self.max_lag, self.max_angle = max_lag, max_angle
        self._generator = pyilqr.PoseReference(
            pyilqr.ReferenceLimits(speed, acceleration, angular_speed, angular_acceleration), self.dt)
        self.tick = 0  # time t = tick * dt, without accumulated rounding
        self.actual = None  # the last actual pose given to step()
        self.reset(start)

    @property
    def limits(self):
        return self._generator.limits

    @limits.setter
    def limits(self, limits):
        self._generator.limits = limits

    def set_limits(self, **values):
        """Change some limits, e.g. ``set_limits(speed=.5)``."""
        limits = self._generator.limits
        for name, value in values.items():
            setattr(limits, name, float(value))
        self._generator.limits = limits

    def reset(self, pose):
        """Place the reference at a pose, at rest."""
        position, quaternion = _pose(pose)
        self._hold = IDENTITY if quaternion is None else quaternion
        self._generator.reset(position, self._hold)

    @property
    def t(self):
        return self.tick*self.dt

    @property
    def position(self):
        return np.asarray(self._generator.position)

    @property
    def quaternion(self):
        return np.asarray(self._generator.quaternion)

    @property
    def velocity(self):
        return np.asarray(self._generator.velocity)

    @property
    def angular_velocity(self):
        return np.asarray(self._generator.angular_velocity)

    def goal(self, t=None):
        """The conditioned goal at time t (default: now)."""
        position, quaternion = _pose(self.source(self.t if t is None else t))
        if self.workspace is not None:
            position = self.workspace(position)
        quaternion = self._hold if quaternion is None else quaternion
        if self.actual is not None and self.max_lag is not None:
            actual_position, actual_quaternion = self.actual
            position = np.asarray(pyilqr.clampToBall(position, actual_position, self.max_lag))
            if actual_quaternion is not None:
                quaternion = np.asarray(pyilqr.clampRotation(quaternion, actual_quaternion, self.max_angle))
        return position, quaternion

    def preview(self, nodes):
        """The reference over the next nodes + 1 ticks, (3 x nodes+1,
        4 x nodes+1): column 0 is the current reference, column 1 what
        ``step`` produces next. Nothing changes."""
        if getattr(self.source, "exact_preview", False):
            goals = [self.goal((self.tick + k)*self.dt) for k in range(nodes)]
            positions, quaternions = self._generator.preview_along(
                np.stack([g[0] for g in goals], axis=1), np.stack([g[1] for g in goals], axis=1))
        else:
            positions, quaternions = self._generator.preview(*self.goal(), nodes=nodes)
        return np.asarray(positions), np.asarray(quaternions)

    def step(self, actual=None):
        """Advance one tick and return (position, quaternion). actual: the
        robot's pose (position, or (position, quaternion)) for anti-windup;
        it also conditions later previews."""
        if actual is not None:
            self.actual = _pose(actual)
        position, quaternion = self._generator.step(*self.goal())
        self.tick += 1
        return np.asarray(position), np.asarray(quaternion)
