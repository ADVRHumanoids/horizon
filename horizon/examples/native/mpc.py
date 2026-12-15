"""Shared pieces of the real-time iteration (MPC) lessons 12 and 13.

The tool reference (a circle, or a Viser gizmo approached at bounded speed),
the live viewer and the command-line options. Each lesson keeps its own
control loop, which is what it teaches.
"""

import numpy as np


def add_options(parser, track_weight=30., posture_weight=.3):
    """Lesson 12/13 command-line options, passed to parse_options(configure=).
    Weights follow the term convention: running terms integrate over time."""
    parser.add_argument("--interactive", action="store_true",
                        help="track a Viser gizmo instead of the circle (implies a live viewer)")
    parser.add_argument("--duration", type=float, default=8.,
                        help="simulated seconds to track the circle")
    parser.add_argument("--iterations-per-tick", type=int,
                        help="iLQR iterations per control tick; default 1 (real-time iteration) "
                             "for the circle, 3 with --interactive so the feet stay fixed when "
                             "the gizmo jumps")
    parser.add_argument("--track-weight", type=float, default=track_weight,
                        help="tool tracking weight (running; the final node counts as one more interval)")
    parser.add_argument("--posture-weight", type=float, default=posture_weight,
                        help="weight of the joint posture residual towards the initial pose (0: off)")
    parser.add_argument("--target-speed", type=float, default=.3,
                        help="speed limit [m/s] of the interactive target following the gizmo")
    parser.add_argument("--target-acceleration", type=float, default=.5,
                        help="acceleration limit [m/s^2] of the interactive target")
    parser.add_argument("--settle", type=float, default=2.,
                        help="seconds excluded from the tracking error (blend onto the circle)")


def circle_reference(start, center, radius, period, blend):
    """Tool reference: blend from the start onto a vertical circle (x-z plane)."""
    start, center = np.asarray(start, float), np.asarray(center, float)

    def reference(t):
        angle = 2 * np.pi * t / period
        point = center + radius * np.array([np.sin(angle), 0., np.cos(angle)])
        s = np.clip(t / blend, 0., 1.)
        s = s * s * (3 - 2 * s)  # smoothstep from the start onto the circle
        return (1 - s) * start + s * point
    return reference


class TargetReference:
    """Tool targets over the prediction horizon, one column per node.

    The circle is previewed exactly. The gizmo can jump, but RTI tracks a
    problem that changes smoothly, and the robot cannot react to a step in
    target velocity without large inertial forces: the target starts at the
    tool and approaches the gizmo with bounded speed and acceleration, braking
    to stop on it. The horizon previews that approach for the current gizmo.
    """

    # The circle (and the gizmo's start) relative to the initial tool position.
    CENTER = np.array([.3, 0., -.3])

    def __init__(self, tool0, nodes, dt, options, viewer=None):
        self.home = np.asarray(tool0, float) + self.CENTER
        self._circle = circle_reference(tool0, self.home, .15, 4., 2.)
        self._nodes, self._dt = nodes, dt
        self._speed, self._acceleration = options.target_speed, options.target_acceleration
        self._viewer = viewer if options.interactive else None
        self._position, self._velocity = np.asarray(tool0, float).copy(), np.zeros(3)

    def _step(self, position, velocity, goal):
        gap = goal - position
        distance = np.linalg.norm(gap)
        # Cruise at the speed limit, but slow enough to stop at the goal.
        speed = min(self._speed, np.sqrt(2*self._acceleration*distance))
        desired = gap*(speed/distance) if distance > 1e-9 else np.zeros(3)
        change = desired - velocity
        limit = self._acceleration*self._dt
        if np.linalg.norm(change) > limit:
            change *= limit/np.linalg.norm(change)
        velocity = velocity + change
        return position + self._dt*velocity, velocity

    def __call__(self, t):
        steps = np.arange(self._nodes + 1)
        if self._viewer is None:
            return np.stack([self._circle(t + k*self._dt) for k in steps], axis=1)
        goal = self._viewer.gizmo_position()
        path = [self._position]
        position, velocity = self._position, self._velocity
        for _ in range(self._nodes):
            position, velocity = self._step(position, velocity, goal)
            path.append(position)
            if len(path) == 2:
                self._position, self._velocity = position, velocity
        return np.stack(path, axis=1)


class LiveViewer:
    """Viser scene updated by the control loop: robot, target, prediction and,
    optionally, contact forces."""

    def __init__(self, robot, urdf, options, q0, target, contacts=("contact_1", "contact_2",
                                                                  "contact_3", "contact_4")):
        from horizon import viz
        self._robot, self._contacts = robot, list(contacts)
        self.view = viz.live(robot, q0, urdf=urdf, host=options.viewer_host, port=options.viewer_port,
                             camera=((2.8, 2.2, 2.0), (0.3, 0, 0.3)),
                             legend="Orange: target · Blue: predicted tool path · Green: contact forces"
                                    + (" · drag the gizmo" if options.interactive else ""))
        self.server = self.view.server
        self.view.marker("target", target)
        self.gizmo = self.view.gizmo("gizmo", at=target) if options.interactive else None

    def gizmo_position(self):
        return np.asarray(self.gizmo.position, float)

    def update(self, q, target, prediction, status, forces=None, newtons_per_meter=600.):
        segments = {}
        if forces is not None:
            feet = np.asarray(self._robot.framePositions(self._contacts, q)).T
            tips = feet + np.reshape(forces, (-1, 3)) / newtons_per_meter
            segments["forces"] = (np.stack((feet, tips), axis=1), "force")
        self.view.update(q, markers={"target": target}, paths={"prediction": prediction},
                         segments=segments, text=status)

    def draw_due(self, started, t, max_skipped=4):
        return self.view.draw_due(started, t, max_skipped)

    def pace(self, started, t):
        self.view.pace(started, t)

    def close(self):
        self.view.close()


def report(log, timings, dt, settle):
    """Print tick timing and tracking; return (tracking errors, foot drift)."""
    times, errors, drift = (np.asarray(column) for column in zip(*log))
    tracking = errors[times > settle]
    ms = 1e3 * np.asarray(timings)
    print(f"Ticks: {len(log)} at {1/dt:.0f} Hz; solve time per tick mean {ms.mean():.1f} ms, "
          f"max {ms.max():.1f} ms (budget {1e3*dt:.0f} ms)")
    if tracking.size:
        print(f"Tool tracking error after {settle:g} s: rms {100*np.sqrt(np.mean(tracking**2)):.2f} cm, "
              f"max {100*tracking.max():.2f} cm; foot drift max {drift.max():.2g} m")
    return tracking, drift
