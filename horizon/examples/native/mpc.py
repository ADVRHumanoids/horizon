"""Shared pieces of the real-time iteration (MPC) lessons 12 and 13.

The tool reference (a circle, or a Viser gizmo approached at bounded speed),
the live viewer and the command-line options. Each lesson keeps its own
control loop, which is what it teaches.
"""

import numpy as np


def add_options(parser):
    """Lesson 12/13 command-line options, passed to parse_options(configure=)."""
    parser.add_argument("--interactive", action="store_true",
                        help="track a Viser gizmo instead of the circle (implies a live viewer)")
    parser.add_argument("--duration", type=float, default=8.,
                        help="simulated seconds to track the circle")
    parser.add_argument("--iterations-per-tick", type=int,
                        help="iLQR iterations per control tick; default 1 (real-time iteration) "
                             "for the circle, 3 with --interactive so the feet stay fixed when "
                             "the gizmo jumps")
    parser.add_argument("--track-weight", type=float, default=30.,
                        help="tool tracking residual weight")
    parser.add_argument("--posture-weight", type=float, default=.3,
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
        import tempfile
        import viser
        import yourdfpy
        from viser.extras import ViserUrdf
        from horizon.examples.native.visualization import _viewer_urdf, _free_port

        self._robot, self._contacts = robot, list(contacts)
        self._directory = tempfile.TemporaryDirectory(prefix="horizon-mpc-")
        prepared, self._base_frame = _viewer_urdf(urdf, self._directory.name)
        host = options.viewer_host
        port = options.viewer_port or _free_port(host)
        self.server = viser.ViserServer(host=host, port=port)
        self.server.scene.set_up_direction("+z")
        feet = robot.framePositions(self._contacts, q0)
        self.server.scene.add_grid("/ground", width=4, height=4, cell_size=.2, section_size=1,
                                   position=(0, 0, float(np.min(feet[2])) - .01))
        self._root = self.server.scene.add_frame("/robot", show_axes=False)
        self._urdf = ViserUrdf(self.server, yourdfpy.URDF.load(prepared, load_meshes=True,
                                                               build_scene_graph=True),
                               root_node_name="/robot")
        self._joints = [robot.joint_iq(name) for name in self._urdf.get_actuated_joint_names()]
        self._target = self.server.scene.add_icosphere("/target", radius=.03, color=(240, 100, 35),
                                                       position=tuple(target))
        self.gizmo = (self.server.scene.add_transform_controls(
            "/gizmo", scale=.25, disable_rotations=True, position=tuple(target))
            if options.interactive else None)
        self._handles = {}
        self.status = self.server.gui.add_markdown("")
        self.server.gui.add_markdown(
            "Orange: target · Blue: predicted tool path · Green: contact forces"
            + (" · drag the gizmo" if options.interactive else ""))

        @self.server.on_client_connect
        def camera(client):
            client.camera.position = (2.8, 2.2, 2.0)
            client.camera.look_at = (0.3, 0, 0.3)
            client.camera.up_direction = (0, 0, 1)
        print(f"Viser: http://{host}:{self.server.get_port()} (Ctrl-C to stop)", flush=True)

    def gizmo_position(self):
        return np.asarray(self.gizmo.position, float)

    def _segments(self, name, segments, color):
        if name in self._handles:
            self._handles[name].remove()
        self._handles[name] = self.server.scene.add_line_segments(
            name, segments, color, line_width=3)

    def update(self, q, target, prediction, status, forces=None, newtons_per_meter=600.):
        if self._base_frame is not None:
            pose = np.asarray(self._robot.framePose(self._base_frame, q)).reshape(7)
            self._root.position = pose[:3]
            self._root.wxyz = pose[[6, 3, 4, 5]]
        self._urdf.update_cfg(q[self._joints])
        self._target.position = tuple(target)
        self._segments("/prediction", np.stack((prediction[:-1], prediction[1:]), axis=1),
                       (40, 150, 220))
        if forces is not None:
            feet = np.asarray(self._robot.framePositions(self._contacts, q)).T
            tips = feet + np.reshape(forces, (-1, 3)) / newtons_per_meter
            self._segments("/forces", np.stack((feet, tips), axis=1), (40, 180, 80))
        self.status.content = status

    def draw_due(self, started, t, max_skipped=4):
        """Whether to draw this tick: drawing costs a few ms of Python, so a
        control loop running behind the wall clock skips frames (but not more
        than max_skipped in a row) rather than falling further behind."""
        import time
        behind = time.monotonic() - started > t
        self._skipped = getattr(self, "_skipped", 0) + 1 if behind else 0
        if self._skipped > max_skipped:
            self._skipped = 0
        return self._skipped == 0

    def pace(self, started, t):
        """Sleep until simulated time t catches up with the wall clock."""
        import time
        time.sleep(max(0., started + t - time.monotonic()))

    def close(self):
        try:
            self.server.stop()
        except RuntimeError as error:
            if str(error) != "Event loop is closed":
                raise
        self._directory.cleanup()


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
