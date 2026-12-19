"""Interactive closed-loop IK in Viser: drag a gizmo, Kyon follows (fixed feet).

The single-node iLQR IK of single_node_ik.py running as a real-time
controller: every 10 ms tick runs a few warm-started iterations from the
current configuration towards the commanded target, which follows the gizmo
at a bounded speed. Collisions (self, environment), the CoM margin and joint
limits are enforced as in the online benchmark; pick the scene, the
formulation and the initial-state QP backend in the panel.

  python interactive_ik.py                       # pillar, hard + DAQP
  python interactive_ik.py --case shelf_slot --formulation soft --qp none
  python interactive_ik.py --control velocity --velocity-limit .5
  then open http://127.0.0.1:8080

"Control" picks the IK: position (q is the free initial state of a problem
without dynamics, the step is limited by the damping cost) or velocity (q0 is
the current configuration, fixed; the input is the joint velocity, bounded by
"Velocity limit"; every term acts on q1 = q0 + v dt). With a QP backend the
velocity limit and the hard terms are rows of iLQR's QP over v. Velocity
control is online only.

Controls: with "Online" on, drag the gizmo and the robot follows it (the
commanded target, in orange, follows the gizmo at "Target speed"). With
"Online" off, move the gizmo and press "Solve": one offline solve from the
current pose to the gizmo, retried from random arm configurations up to
"Restarts" times, like single_node_ik.py offline --restarts. The iterations
of every attempt are replayed (the tool path of each attempt is drawn; the
iterates are not a motion), then the best result is shown with a summary
of the attempts. "Solve" also works online. "Reset" returns to the start pose.
"""
import argparse
import gc
import threading
import time

import numpy as np

from horizon import reference
from horizon.examples.native.reaching_scene import CASES, FEET, URDF, obstacle_meshes
from horizon.examples.native.single_node_ik import REACHED, SingleNodeIK, feasible

GIZMO_COLOR = (240, 100, 35)
# hxx_reg slider: log10 of the value; its minimum means 0 (no regularization).
REG_LOG_MIN, REG_LOG_MAX = -7., 4.


def regularization(log_value):
    return 0. if log_value <= REG_LOG_MIN else 10.**log_value


class App:
    def __init__(self, server, args):
        from horizon import viz
        from horizon.robot import NativeRobot
        from horizon.solvers import pyilqr

        self.server, self.args = server, args
        self.lock = threading.Lock()
        self.requests = {}  # GUI thread -> control loop
        self.ik = None
        self.scene_handles = []
        self.rng = np.random.default_rng(args.seed)

        # The case's scene adds its own ground (at the feet).
        self.robot_scene = viz.RobotScene(NativeRobot(URDF), urdf=URDF, server=server, ground=None,
                                          camera=((2.4, -2.0, 1.8), (.4, 0, .6)), quiet=True)

        gui = server.gui
        backends = ["none"] + list(pyilqr.availableQpSolvers())
        with gui.add_folder("Problem"):
            self.case_menu = gui.add_dropdown("Case", list(CASES), initial_value=args.case)
            self.formulation_menu = gui.add_dropdown("Formulation", ("hard", "soft"), initial_value=args.formulation)
            self.qp_menu = gui.add_dropdown("QP backend", backends, initial_value=args.qp)
            self.control_menu = gui.add_dropdown("Control", ("position", "velocity"), initial_value=args.control,
                                                 hint="position: free q, no dynamics. velocity: fixed q0, "
                                                      "input v, q1 = q0 + v dt")
            self.note = gui.add_markdown("")
        with gui.add_folder("Control"):
            self.online = gui.add_checkbox("Online", initial_value=not args.offline,
                                           hint="On: follow the gizmo every tick. Off: solve on 'Solve' only")
            self.iterations = gui.add_slider("Iterations per tick", min=1, max=10, step=1,
                                             initial_value=args.iterations)
            self.speed = gui.add_slider("Target speed [m/s]", min=.05, max=2., step=.05, initial_value=args.speed)
            self.acceleration = gui.add_slider("Target acceleration [m/s²]", min=.1, max=10., step=.1,
                                               initial_value=args.acceleration)
            self.velocity_limit = gui.add_slider("Velocity limit [rad/s]", min=.05, max=5., step=.05,
                                                 initial_value=args.velocity_limit,
                                                 hint="Joint velocity bound of velocity control (hard with a "
                                                      "QP backend, else a penalty)")
            initial = REG_LOG_MIN if args.hxx_reg <= 0 else float(np.clip(np.log10(args.hxx_reg),
                                                                          REG_LOG_MIN, REG_LOG_MAX))
            self.hxx_reg = gui.add_slider("log10 hxx_reg (min: 0)", min=REG_LOG_MIN, max=REG_LOG_MAX, step=.25,
                                          initial_value=initial,
                                          hint="Floor of iLQR's state-Hessian regularization: it damps the step "
                                               "in q (it grows on rejected steps and shrinks back to this value)")
            to_case = gui.add_button("Gizmo to the case target")
            to_tool = gui.add_button("Gizmo to the tool")
            reset = gui.add_button("Reset")
        with gui.add_folder("Offline solve"):
            self.restarts = gui.add_slider("Restarts", min=0, max=50, step=1, initial_value=args.restarts)
            self.max_iterations = gui.add_slider("Max iterations", min=10, max=500, step=10,
                                                 initial_value=args.max_iterations)
            self.show_iterations = gui.add_checkbox("Show iterations", initial_value=True)
            self.replay_rate = gui.add_slider("Replay [iterations/s]", min=1, max=100, step=1, initial_value=20)
            self.solve_button = solve = gui.add_button(
                "Solve", hint="From the current pose to the gizmo, with random restarts (position control)")
            self.replay_button = replay = gui.add_button("Replay last solve")
            self.attempts_text = gui.add_markdown("")
        with gui.add_folder("View"):
            self.show_spheres = gui.add_checkbox("Collision spheres", initial_value=False)
        self.status = gui.add_markdown("")

        for menu in (self.case_menu, self.formulation_menu, self.qp_menu, self.control_menu):
            menu.on_update(lambda _: self.request("build"))
        self.velocity_limit.on_update(lambda _: self.request("velocity_limit"))
        to_case.on_click(lambda _: self.request("gizmo", np.asarray(CASES[self.case_menu.value].target, float)))
        to_tool.on_click(lambda _: self.request("gizmo", None))
        solve.on_click(lambda _: self.request("solve"))
        replay.on_click(lambda _: self.request("replay"))
        self.online.on_update(lambda _: self.request("mode"))
        reset.on_click(lambda _: self.request("reset"))
        self.hxx_reg.on_update(lambda _: self.request("hxx_reg"))

        self.gizmo = server.scene.add_transform_controls("/gizmo", scale=.2, disable_rotations=True)
        self.commanded_marker = server.scene.add_icosphere("/commanded", radius=.025, color=GIZMO_COLOR)
        self.case_marker = None
        self.spheres = []
        self.paths = []          # tool paths of the last solve's attempts
        self.frames, self.frame = [], 0.   # replay: (q, attempt, iteration) per frame
        self.last_solve = None

    def request(self, kind, value=True):
        with self.lock:
            self.requests[kind] = value

    # ------------------------------------------------------------- problem ---
    def build(self):
        """(Re)build the IK for the selected case, formulation and backend."""
        case_name, formulation, qp = self.case_menu.value, self.formulation_menu.value, self.qp_menu.value
        warning = ""
        if formulation == "hard" and qp == "none":
            qp = self.qp_menu.value = "daqp" if "daqp" in self.qp_menu.options else self.qp_menu.options[1]
            with self.lock:
                self.requests.pop("build", None)  # the programmatic change above
            warning = f"\n\n**hard needs a QP backend**: using {qp}"
        self.status.content = f"building {case_name} ({formulation}, {qp}) ..."
        self.ik = None
        gc.collect()  # release the previous batched costs first
        case = CASES[case_name]
        options = {} if qp == "none" else {"ilqr.initial_state_qp": qp}
        control = self.control_menu.value
        self.ik = SingleNodeIK(case, iterations=1, options=options, damping=self.args.damping,
                               formulation=formulation, control=control, dt=self.args.dt,
                               velocity_limit=self.velocity_limit.value)
        self.case = case
        velocity = control == "velocity"
        self.velocity_limit.disabled = not velocity
        self.solve_button.disabled = self.replay_button.disabled = velocity
        self._apply_regularization()
        self.note.content = f"*{case.note}*" + ("" if case.reachable else " (unreachable)") + warning
        self._show_scene()
        self.reset()
        if velocity and not self.online.value:
            self.online.value = True  # velocity control is online only
            with self.lock:
                self.requests.pop("mode", None)
            self.set_mode()
        self.online.disabled = velocity

    def _apply_regularization(self):
        self.ik.solver.ilqr.setStateRegularization(regularization(self.hxx_reg.value))

    def _show_scene(self):
        for handle in self.scene_handles:
            handle.remove()
        self.scene_handles = []
        scene, robot, add = self.ik.scene, self.ik.robot, self.server.scene
        feet = np.asarray(robot.framePositions(FEET, scene["q0"])).reshape(3, -1)
        self.scene_handles.append(add.add_grid("/ground", width=4, height=4, cell_size=.2, section_size=1,
                                               position=(0, 0, float(feet[2].min()) - .01)))
        for i, point in enumerate(feet.T):
            self.scene_handles.append(add.add_icosphere(f"/contact/{i}", radius=.025, color=(40, 150, 220),
                                                        position=tuple(point)))
        for i, mesh in enumerate(obstacle_meshes(self.case)):
            self.scene_handles.append(add.add_mesh_simple(f"/obstacle/{i}", mesh.vertices, mesh.faces,
                                                          color=(200, 70, 70), opacity=.6))
        self.scene_handles.append(add.add_icosphere("/case_target", radius=.02, color=(120, 120, 120),
                                                    opacity=.6, position=tuple(self.case.target)))
        for handle in self.spheres:
            handle.remove()
        self.spheres = [add.add_icosphere(f"/collision/{i}", radius=radius, color=(55, 160, 220), opacity=.25,
                                          subdivisions=1, visible=False)
                        for i, (_, _, radius) in enumerate(scene["full"].spheres)]

    def reset(self):
        self.q = self.ik.scene["q0"].copy()
        self.commanded = self.ik.tool(self.q)
        # Warm up on the start pose (the first solve pays for allocations).
        self.q, _ = self.ik.solve(self.q, self.commanded, max_iterations=30)
        self._place(self.ik.tool(self.q))
        self.gizmo.position = tuple(self.commanded)
        self.ticks, self.times, self.qp_failures, self.velocities = 0, [], 0, []
        for handle in self.paths:
            handle.remove()
        self.paths, self.frames, self.last_solve = [], [], None
        self.attempts_text.content = ""
        self.solve_note = self.replay_text = ""

    def solve_offline(self):
        """Offline solve from the current pose to the gizmo, with random restarts,
        recording every attempt's iterates for the replay."""
        target = np.array(self.gizmo.position, float)  # a copy: Viser updates its array in place
        self.status.content = "solving ..."
        q, best, totals, attempts = self.ik.solve_with_restarts(
            self.q, target, int(self.restarts.value), self.rng, max_iterations=int(self.max_iterations.value),
            record=True)
        self.q = q
        self._place(target)
        history = best.pop("history")
        self.last_solve = dict(history=history, best=best)
        self.solve_note = (f"**last solve** {'feasible' if best['success'] else 'NOT feasible'}, "
                           f"error {100*best['tool_error']:.2f} cm, {attempts} attempt(s), "
                           f"{totals['iterations']} iterations, {1e3*totals['time']:.0f} ms")
        winner = min(range(len(history)), key=lambda i: (not history[i]["result"]["success"],
                                                          history[i]["result"]["tool_error"]))
        rows = ["| attempt | start | iterations | error | result |", "|---|---|---|---|---|"]
        for i, attempt in enumerate(history):
            r = attempt["result"]
            rows.append(f"| {i+1}{' ✓' if i == winner else ''} | {'current pose' if i == 0 else 'random arms'} | "
                        f"{len(attempt['iterates'])-1} | {100*r['tool_error']:.2f} cm | "
                        f"{'feasible' if r['success'] else 'infeasible'} |")
        self.attempts_text.content = "\n".join(rows)
        self._draw_paths(winner)
        if self.show_iterations.value:
            self.start_replay()

    def _draw_paths(self, winner):
        """The tool path of every attempt (green: the one kept)."""
        for handle in self.paths:
            handle.remove()
        self.paths = []
        for i, attempt in enumerate(self.last_solve["history"]):
            points = np.array([self.ik.tool(q) for q in attempt["iterates"]])
            if len(points) < 2:
                continue
            color = (40, 170, 80) if i == winner else (150, 150, 150)
            self.paths.append(self.server.scene.add_line_segments(
                f"/attempt_path/{i}", np.stack((points[:-1], points[1:]), axis=1), color,
                line_width=4 if i == winner else 2))

    def start_replay(self):
        if self.last_solve is None:
            return
        history = self.last_solve["history"]
        self.frames = [(q, i, k) for i, attempt in enumerate(history) for k, q in enumerate(attempt["iterates"])]
        self.frames.append((self.q, None, None))  # the final result
        self.frame = 0.

    def _place(self, position):
        """Put the commanded target at a position, at rest."""
        self.commanded = np.asarray(position, float).copy()
        if getattr(self, "reference", None) is None:
            self.reference = reference.Reference(
                lambda t: np.array(self.gizmo.position, float), dt=self.args.dt, start=self.commanded,
                speed=self.speed.value, acceleration=self.acceleration.value, max_lag=self.args.max_lag)
        else:
            self.reference.reset(self.commanded)

    def set_mode(self):
        online = self.online.value
        for control in (self.iterations, self.speed, self.acceleration):
            control.disabled = not online
        self.commanded_marker.visible = online
        # Going online, start from rest: the commanded target leaves the tool.
        self._place(self.ik.tool(self.q))

    # ------------------------------------------------------------ the loop ---
    def run(self):
        self.build()
        self.set_mode()
        dt, self._last_status = self.args.dt, 0.
        next_tick = time.monotonic()
        while True:
            with self.lock:
                requests, self.requests = self.requests, {}
            if "build" in requests:
                self.build()
                next_tick = time.monotonic()
            if "hxx_reg" in requests:
                self._apply_regularization()
            if "velocity_limit" in requests and self.ik.control == "velocity":
                self.ik.set_velocity_limit(self.velocity_limit.value)
            if "reset" in requests:
                self.reset()
            if "gizmo" in requests:
                position = requests["gizmo"]
                self.gizmo.position = tuple(self.ik.tool(self.q) if position is None else position)
            if "mode" in requests:
                self.set_mode()
            if "solve" in requests and self.ik.control == "position":
                self.solve_offline()
                next_tick = time.monotonic()
            if "replay" in requests:
                self.start_replay()

            if self.frames:
                # Replaying a solve: the control loop waits.
                index = min(int(self.frame), len(self.frames) - 1)
                q, attempt, iteration = self.frames[index]
                self._draw(q)
                history = self.last_solve["history"]
                if attempt is None:
                    self.replay_text = "**final result**"
                    self.frames = []
                else:
                    self.replay_text = (f"**replay** attempt {attempt+1}/{len(history)}, iteration {iteration}/"
                                        f"{len(history[attempt]['iterates'])-1}, tool error "
                                        f"{100*np.linalg.norm(self.ik.tool(q) - self.commanded):.1f} cm")
                    # Linger on the last iterate of an attempt.
                    last = iteration == len(history[attempt]["iterates"]) - 1
                    self.frame += self.replay_rate.value*dt/(8 if last else 1)
                self._report_if_due()
                next_tick = self._sleep(next_tick, dt)
                continue

            if self.online.value:
                # The commanded target moves towards the gizmo with bounded
                # speed and acceleration (horizon.reference): one RTI iteration
                # per tick only tracks a target close to the previous one.
                self.reference.set_limits(speed=self.speed.value, acceleration=self.acceleration.value)
                self.commanded, _ = self.reference.step(actual=self.ik.tool(self.q))
                previous = self.q
                self.q, info = self.ik.solve(self.q, self.commanded, max_iterations=int(self.iterations.value))
                step = np.asarray(self.ik.robot.difference(previous, self.q)).ravel()[6:]
                self.velocities.append(np.abs(step).max()/dt)
                self.times.append(info["time"])
                self.qp_failures += info["qp_failures"]
                self.ticks += 1
            self._draw()
            self._report_if_due()
            next_tick = self._sleep(next_tick, dt)

    def _report_if_due(self):
        now = time.monotonic()
        if now - self._last_status > .2:
            self._report()
            self._last_status = now

    @staticmethod
    def _sleep(next_tick, dt):
        next_tick += dt
        time.sleep(max(0., next_tick - time.monotonic()))
        if time.monotonic() - next_tick > 5*dt:
            next_tick = time.monotonic()  # fell behind (a rebuild, a solve): do not catch up
        return next_tick

    def _draw(self, q=None):
        robot = self.ik.robot
        q = self.q if q is None else q
        self._shown = q
        self.robot_scene.show(q)
        self.commanded_marker.position = tuple(self.commanded)
        show = self.show_spheres.value
        if show:
            centers = np.asarray(robot.sphereCenters(q, self.ik.scene["full"].native)).reshape(3, -1)
        for i, handle in enumerate(self.spheres):
            handle.visible = show
            if show:
                handle.position = centers[:, i]

    def _report(self):
        gizmo = np.array(self.gizmo.position, float)  # a copy: Viser updates its array in place
        r = self.ik.report(self._shown, gizmo)  # the replayed iterate during a replay
        ok = feasible(self.case, dict(r, tool_error=0.))  # constraints only
        recent = np.asarray(self.times[-50:]) if self.times else np.zeros(1)
        self.status.content = "\n".join([
            (f"**tick** {1e3*np.median(recent):.2f} ms median, {1e3*recent.max():.2f} ms max (last 50)"
             if self.online.value else "**offline**: move the gizmo, then Solve"),
            f"**error to gizmo** {100*r['tool_error']:.1f} cm" + (" (reached)" if r["tool_error"] < REACHED else ""),
            f"**clearance** env {100*r['env']:.1f} cm · self {100*r['self']:.1f} cm · CoM margin {100*r['com']:.1f} cm",
            f"**feet drift** {1e3*r['feet']:.2f} mm · **limits** {r['limits']:.1e}",
            f"**constraints** {'satisfied' if ok else 'VIOLATED'} · QP fallbacks {self.qp_failures}",
            (f"**joint velocity** {self.velocities[-1]:.2f} rad/s now, {max(self.velocities[-50:]):.2f} max "
             f"(last 50)" + (f" · limit {self.velocity_limit.value:.2f}" if self.ik.control == "velocity" else "")
             if self.online.value and self.velocities else ""),
            f"**hxx_reg** floor {regularization(self.hxx_reg.value):.2g} · current "
            f"{self.ik.solver.ilqr.getStateRegularization():.2g}",
            self.solve_note,
            self.replay_text,
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="pillar", choices=list(CASES))
    parser.add_argument("--formulation", choices=("hard", "soft"), default="hard")
    parser.add_argument("--qp", default="daqp", help="initial-state QP backend, or none")
    parser.add_argument("--control", choices=("position", "velocity"), default="position",
                        help="position: free q; velocity: fixed q0, input v (online only)")
    parser.add_argument("--velocity-limit", type=float, default=1., help="joint velocity limit [rad/s]")
    parser.add_argument("--iterations", type=int, default=1, help="iLQR iterations per tick")
    parser.add_argument("--speed", type=float, default=.3, help="max speed of the commanded target [m/s]")
    parser.add_argument("--acceleration", type=float, default=2., help="max acceleration of the commanded target [m/s^2]")
    parser.add_argument("--max-lag", type=float, default=None,
                        help="anti-windup: chase the gizmo only within this distance [m] of the tool")
    parser.add_argument("--damping", type=float, default=.3, help="weight of the step from the previous q")
    parser.add_argument("--dt", type=float, default=.01, help="control period [s]")
    parser.add_argument("--hxx-reg", type=float, default=0., help="initial floor of the state regularization")
    parser.add_argument("--offline", action="store_true", help="start with Online off")
    parser.add_argument("--restarts", type=int, default=20, help="random restarts of an offline solve")
    parser.add_argument("--max-iterations", type=int, default=100,
                        help="iteration limit of each offline attempt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solver-output", action="store_true",
                        help="keep iLQR's console output (one line per tick otherwise)")
    parser.add_argument("--viewer-host", default="127.0.0.1")
    parser.add_argument("--viewer-port", type=int, default=8080)
    args = parser.parse_args()

    import viser
    from horizon.solvers import pyilqr

    runtime = pyilqr.KokkosRuntime()  # the batched costs must not outlive it
    server = viser.ViserServer(host=args.viewer_host, port=args.viewer_port)
    print(f"Viser: http://{args.viewer_host}:{server.get_port()} (Ctrl-C to stop)", flush=True)
    if not args.solver_output:
        # iLQR prints to stdout at every tick that hits the iteration limit,
        # i.e. at every tick here; errors still reach stderr.
        import os
        import sys
        sys.stdout.flush()
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    app = App(server, args)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.ik = None
        gc.collect()
        del runtime
        server.stop()


if __name__ == "__main__":
    main()
