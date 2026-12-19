"""Viser views of robot motions, with minimal setup.

Three entry points cover the usual cases:

- ``replay(robot, q, dt)`` plays a solved trajectory with a time slider until
  interrupted (or for ``seconds``);
- ``live(robot, q0)`` returns a non-blocking view that a control loop updates;
- ``watch(solver, robot)`` draws every accepted iterate while a solve runs.

All three build on ``RobotScene``: the robot from its URDF (meshes resolved,
collision spheres shown when meshes are missing, the floating base placed from
its native pose), a ground grid, markers, paths, meshes, collision spheres, a
transform gizmo and a status text. Configurations stay in Horizon's native
ordering. Viser, yourdfpy and trimesh are imported only when a view is made.
"""
import copy
import socket
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

COLORS = {
    "robot": (40, 150, 220),
    "target": (240, 100, 35),
    "obstacle": (220, 55, 60),
    "path": (40, 150, 220),
    "force": (40, 180, 80),
    "contact": (40, 150, 220),
}


def _color(color):
    return COLORS[color] if isinstance(color, str) else tuple(int(c) for c in color)


def resolve_mesh(filename, urdf):
    """Absolute path of a URDF mesh reference (package://, file:// or relative)."""
    urdf = Path(urdf)
    if filename.startswith("package://"):
        package, relative = filename[len("package://"):].split("/", 1)
        for directory in urdf.parents:
            candidate = directory / relative if directory.name == package else directory / package / relative
            if candidate.is_file():
                return candidate.resolve()
        try:
            from ament_index_python.packages import get_package_share_directory
            candidate = Path(get_package_share_directory(package)) / relative
            if candidate.is_file():
                return candidate.resolve()
        except (ImportError, LookupError):
            pass
        raise ValueError(f"Cannot resolve mesh {filename}; make the URDF package available")
    path = Path(filename.removeprefix("file://"))
    if not path.is_absolute():
        path = urdf.parent / path
    if not path.is_file():
        raise ValueError(f"Mesh does not exist: {path}")
    return path.resolve()


def prepare_urdf(path, directory):
    """Write a visual-only URDF into directory; return (path, floating base link).

    ViserUrdf moves scalar joints only: a floating joint is removed and its
    child link is returned, to be placed from the robot's native frame pose.
    Mesh paths become absolute; links without loadable visual meshes show
    their collision spheres instead.
    """
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    floating = [joint for joint in root.findall("joint") if joint.get("type") == "floating"]
    if len(floating) > 1:
        raise ValueError("Viser views support at most one floating base")
    base_frame = None
    if floating:
        joint = floating[0]
        base_frame = joint.find("child").get("link")
        parent = joint.find("parent").get("link")
        root.remove(joint)
        for link in root.findall("link"):
            if link.get("name") == parent:
                root.remove(link)
                break
    for link in root.findall("link"):
        for visual in list(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is not None:
                try:
                    mesh.set("filename", str(resolve_mesh(mesh.get("filename"), path)))
                except (ValueError, OSError):
                    link.remove(visual)
        if not link.findall("visual"):
            for collision in link.findall("collision"):
                if collision.find("geometry/sphere") is not None:
                    visual = ET.SubElement(link, "visual")
                    for child in collision:
                        if child.tag in ("origin", "geometry"):
                            visual.append(copy.deepcopy(child))
        for collision in list(link.findall("collision")):
            link.remove(collision)
    prepared = Path(directory) / "viewer.urdf"
    ET.ElementTree(root).write(prepared, encoding="unicode")
    return prepared, base_frame


def free_port(host="127.0.0.1"):
    """A free TCP port on host (Viser reports port 0 literally)."""
    with socket.socket() as listener:
        listener.bind((host, 0))
        return listener.getsockname()[1]


def _start_server(viser, host, port):
    # Viser's startup scans running processes; with old psutil versions a
    # process exiting during the scan raises FileNotFoundError: try again.
    for attempt in range(5):
        try:
            return viser.ViserServer(host=host, port=port or free_port(host))
        except FileNotFoundError:
            if attempt == 4:
                raise
            time.sleep(.05)


class RobotScene:
    """A Viser server showing one robot, plus named markers, paths and meshes.

    Named items are replaced when added again under the same name, so a loop
    can redraw them every tick. Use as a context manager, or call close().
    """

    def __init__(self, robot, *, urdf=None, server=None, host="127.0.0.1", port=8080,
                 ground="auto", camera=((2.8, 2.2, 2.0), (0.3, 0., 0.3)), legend=None,
                 quiet=False):
        try:
            import viser
            import yourdfpy
            from viser.extras import ViserUrdf
        except ImportError as error:
            raise RuntimeError("Viser views need 'viser', 'yourdfpy' and 'trimesh'") from error
        urdf = urdf or getattr(robot, "urdf", None)
        if urdf is None:
            raise ValueError("pass urdf= (the robot does not know its URDF path)")
        self.robot = robot
        self._directory = tempfile.TemporaryDirectory(prefix="horizon-viz-")
        prepared, self.base_frame = prepare_urdf(urdf, self._directory.name)
        self._owns_server = server is None
        if server is None:
            server = _start_server(viser, host, port)
        self.server = server
        server.scene.set_up_direction("+z")
        self._root = server.scene.add_frame("/robot", show_axes=False)
        self._visual = yourdfpy.URDF.load(prepared, load_meshes=True, build_scene_graph=True)
        self._urdf = ViserUrdf(server, self._visual, root_node_name="/robot")
        self._joints = [robot.joint_iq(name) for name in self._urdf.get_actuated_joint_names()]
        self._ground = ground
        self._items = {}
        self._spheres = None
        self.q = None
        if legend:
            server.gui.add_markdown(legend)
        self._status = None
        position, look_at = camera

        @server.on_client_connect
        def _camera(client):
            client.camera.position = position
            client.camera.look_at = look_at
            client.camera.up_direction = (0, 0, 1)

        if not quiet:
            print(f"Viser: http://{host}:{server.get_port()} (Ctrl-C to stop)", flush=True)

    # robot -------------------------------------------------------------
    def show(self, q):
        """Pose the robot (and its collision spheres) at configuration q."""
        q = np.asarray(q, float).ravel()
        self.q = q
        if self.base_frame is not None:
            pose = np.asarray(self.robot.framePose(self.base_frame, q)).reshape(7)
            self._root.position = pose[:3]
            self._root.wxyz = pose[[6, 3, 4, 5]]
        self._urdf.update_cfg(q[self._joints])
        if self._ground is not None and "/ground" not in self._items:
            self._add_ground()
        if self._spheres is not None:
            handles, geometry, toggle = self._spheres
            visible = toggle.value
            centers = np.asarray(self.robot.sphereCenters(q, geometry.native)).reshape(3, -1) if visible else None
            for i, handle in enumerate(handles):
                handle.visible = visible
                if visible:
                    handle.position = centers[:, i]
        return self

    def _add_ground(self):
        if self._ground == "auto":
            low = float(self._visual.scene.bounds[0][2])
            base = float(self._root.position[2]) if self.base_frame is not None else 0.
            height = base + low - .01
        else:
            height = float(self._ground)
        self._items["/ground"] = self.server.scene.add_grid(
            "/ground", width=4, height=4, cell_size=.2, section_size=1, position=(0, 0, height))

    def spheres(self, geometry, visible=None):
        """Collision spheres (CollisionSpheres) following show(), with a toggle."""
        radii = [radius for _, _, radius in geometry.spheres]
        visible = len(radii) <= 2 if visible is None else visible
        toggle = self.server.gui.add_checkbox("Collision spheres", initial_value=visible)
        handles = [self.server.scene.add_icosphere(f"/collision/{i}", radius=r, color=COLORS["robot"],
                                                   opacity=.2, subdivisions=1, visible=visible)
                   for i, r in enumerate(radii)]
        self._spheres = (handles, geometry, toggle)
        if self.q is not None:
            self.show(self.q)
        return self

    # scene items -------------------------------------------------------
    def _replace(self, name, make):
        name = name if name.startswith("/") else "/" + name
        old = self._items.pop(name, None)
        if old is not None:
            old.remove()
        self._items[name] = handle = make(name)
        return handle

    def marker(self, name, position, color="target", radius=.03, opacity=1.):
        """A sphere at position; returns its handle (move it with .position)."""
        return self._replace(name, lambda n: self.server.scene.add_icosphere(
            n, radius=radius, color=_color(color), opacity=opacity,
            position=tuple(np.asarray(position, float).reshape(3))))

    def path(self, name, points, color="path", width=3):
        """A polyline through points (k x 3)."""
        points = np.asarray(points, float).reshape(-1, 3)
        return self.segments(name, np.stack((points[:-1], points[1:]), axis=1), color, width)

    def segments(self, name, segments, color="path", width=3):
        """Line segments (k x 2 x 3)."""
        return self._replace(name, lambda n: self.server.scene.add_line_segments(
            n, np.asarray(segments, float), _color(color), line_width=width))

    def frame_path(self, frame, trajectory, name=None, color="path"):
        """The path of a robot frame over a configuration trajectory (nq x k)."""
        points = np.array([np.asarray(self.robot.framePositions([frame], q)).reshape(3)
                           for q in np.asarray(trajectory).T])
        return self.path(name or f"path/{frame}", points, color)

    def mesh(self, name, mesh, color="obstacle", opacity=.6):
        """A trimesh mesh or a mesh file, in world coordinates."""
        if isinstance(mesh, (str, Path)):
            import trimesh
            mesh = trimesh.load(str(mesh), force="mesh")
        return self._replace(name, lambda n: self.server.scene.add_mesh_simple(
            n, np.asarray(mesh.vertices), np.asarray(mesh.faces), color=_color(color), opacity=opacity))

    def sphere(self, name, center, radius, color="obstacle", opacity=.6):
        """A spherical obstacle."""
        return self.marker(name, center, color, radius, opacity)

    def gizmo(self, name="gizmo", at=(0., 0., 0.), rotations=False, scale=.25):
        """A draggable transform control; read its .position (and .wxyz)."""
        return self._replace(name, lambda n: self.server.scene.add_transform_controls(
            n, scale=scale, disable_rotations=not rotations, position=tuple(np.asarray(at, float))))

    def text(self, content):
        """Set the status text under the controls."""
        if self._status is None:
            self._status = self.server.gui.add_markdown("")
        self._status.content = content

    # lifetime ----------------------------------------------------------
    def serve(self, seconds=0):
        """Keep the server up for seconds (0: until Ctrl-C)."""
        started = time.monotonic()
        try:
            while not seconds or time.monotonic() - started < seconds:
                time.sleep(.05)
        except KeyboardInterrupt:
            pass

    def close(self):
        if self._owns_server:
            try:
                self.server.stop()
            except RuntimeError as error:
                if str(error) != "Event loop is closed":  # Viser may close its loop first
                    raise
        self._directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


def _trajectory(motion, variable):
    if hasattr(motion, "variables"):  # a Solution
        return np.asarray(motion[variable], float), getattr(motion, "dt", None)
    if isinstance(motion, dict):
        return np.asarray(motion[variable], float), None
    return np.asarray(motion, float), None


def replay(robot, motion, dt=None, *, variable="q", markers=None, paths=(), spheres=None,
           meshes=(), seconds=0, scene=None, **scene_options):
    """Play a trajectory with play/pause and a time slider.

    motion is a configuration trajectory (nq x nodes), a dict or a Solution
    (``variable`` picks the configuration). markers maps names to positions;
    paths lists robot frames whose path to draw; meshes are trimesh meshes,
    mesh files or (center, radius) spheres. Blocks until Ctrl-C, or for
    ``seconds``.
    """
    states, solution_dt = _trajectory(motion, variable)
    dt = dt or solution_dt
    if dt is None:
        raise ValueError("replay needs dt")
    if states.ndim != 2 or states.shape[0] != robot.nq or states.shape[1] < 2:
        raise ValueError("expected a configuration trajectory of shape (nq, nodes)")
    own = scene is None
    scene = scene or RobotScene(robot, **scene_options)
    try:
        scene.show(states[:, 0])
        for name, position in (markers or {}).items():
            scene.marker(name, position)
        for frame in paths:
            scene.frame_path(frame, states)
        for i, item in enumerate(meshes):
            if isinstance(item, tuple):
                scene.sphere(f"obstacle/{i}", *item)
            else:
                scene.mesh(f"obstacle/{i}", item)
        if spheres is not None:
            scene.spheres(spheres)
        duration = dt * (states.shape[1] - 1)
        play = scene.server.gui.add_checkbox("Play", initial_value=True)
        clock = scene.server.gui.add_slider("Time [s]", min=0, max=duration, step=dt / 10, initial_value=0)

        @clock.on_update
        def _seek(event):
            if event.client is not None:
                play.value = False

        started = previous = time.monotonic()
        try:
            while not seconds or time.monotonic() - started < seconds:
                now = time.monotonic()
                if play.value:
                    clock.value = (clock.value + now - previous) % duration
                previous = now
                # Show knots exactly: no interpolation across quaternion coordinates.
                scene.show(states[:, min(round(clock.value / dt), states.shape[1] - 1)])
                time.sleep(1 / 30)
        except KeyboardInterrupt:
            pass
    finally:
        if own:
            scene.close()


class LiveView(RobotScene):
    """A RobotScene for control loops: draw only when on time, pace to real time."""

    def update(self, q, *, markers=None, paths=None, segments=None, text=None):
        self.show(q)
        for name, position in (markers or {}).items():
            handle = self._items.get(name if name.startswith("/") else "/" + name)
            if handle is None:
                self.marker(name, position)
            else:
                handle.position = tuple(np.asarray(position, float).reshape(3))
        for name, points in (paths or {}).items():
            self.path(name, points)
        for name, (value, color) in (segments or {}).items():
            self.segments(name, value, color)
        if text is not None:
            self.text(text)

    def draw_due(self, started, t, max_skipped=4):
        """Whether to draw at simulated time t: a loop running behind the wall
        clock skips frames (at most max_skipped in a row) to catch up."""
        behind = time.monotonic() - started > t
        self._skipped = getattr(self, "_skipped", 0) + 1 if behind else 0
        if self._skipped > max_skipped:
            self._skipped = 0
        return self._skipped == 0

    @staticmethod
    def pace(started, t):
        """Sleep until simulated time t catches up with the wall clock."""
        time.sleep(max(0., started + t - time.monotonic()))


class GizmoSource:
    """A gizmo as a horizon.reference source: its position, and with
    rotations=True its (position, quaternion (x, y, z, w))."""

    def __init__(self, gizmo, rotations=False):
        self.gizmo, self.rotations = gizmo, rotations

    def __call__(self, t=None):
        position = np.array(self.gizmo.position, float)  # a copy: Viser updates in place
        if not self.rotations:
            return position
        w, x, y, z = np.asarray(self.gizmo.wxyz, float)
        return position, np.array([x, y, z, w])


def live(robot, q0, **scene_options):
    """A non-blocking LiveView showing q0."""
    return LiveView(robot, **scene_options).show(q0)


def watch(solver, robot, *, variable="q", paths=(), every=1, scene=None, **scene_options):
    """Draw each accepted iterate of solver (a Horizon iLQR solver) while it
    solves: the robot at the last node, frame paths, and a status line. The
    solver's own iteration report keeps running. Returns the scene."""
    scene = scene or RobotScene(robot, **scene_options)
    offset, dim = solver.prb.getState().getVarIndex(variable)
    report = solver._iter_callback

    def callback(result):
        report(result)
        if result.accepted and result.iter % every == 0:
            states = np.asarray(result.xtrj)[offset:offset + dim]
            scene.show(states[:, -1])
            for frame in paths:
                scene.frame_path(frame, states)
            scene.text(f"iteration {result.iter} · cost {result.cost:.4g} · "
                       f"violation {result.constraint_violation:.2e} · alpha {result.alpha:g}")
        return True

    solver.set_iteration_callback(callback)
    return scene
