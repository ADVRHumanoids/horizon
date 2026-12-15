"""Optional trajectory viewers shared by the native walkthrough.

The numerical examples do not import Viser, yourdfpy or matplotlib until the
user requests visualization. Robot configurations remain in Horizon's native
ordering; joint names map them to the viewer's URDF ordering.
"""
import time

import numpy as np


def visualize_drive(trajectory, dt, options, *, target=None):
    """Plot the differential-drive path and heading over time."""
    import matplotlib.pyplot as plt

    states = np.asarray(trajectory)
    time_axis = np.arange(states.shape[1]) * dt
    fig, (path, heading) = plt.subplots(1, 2, figsize=(9, 4))
    path.plot(states[0], states[1], "-o", markersize=2, label="trajectory")
    path.scatter([states[0, 0], states[0, -1]], [states[1, 0], states[1, -1]],
                 c=["tab:green", "tab:red"], label="start / finish")
    if target is not None:
        path.scatter([target[0]], [target[1]], marker="x", color="tab:orange", label="target")
    path.set(xlabel="x [m]", ylabel="y [m]", title="Differential-drive path")
    path.axis("equal")
    path.grid(True)
    path.legend()
    heading.plot(time_axis, states[2])
    heading.set(xlabel="Time [s]", ylabel="Heading [rad]", title="Orientation")
    heading.grid(True)
    fig.tight_layout()
    if options.visualization_seconds:
        plt.show(block=False)
        time.sleep(options.visualization_seconds)
        plt.close(fig)
    else:
        plt.show()


def visualize_robot(robot, urdf, trajectory, dt, options, *, target=None,
                    collision_spheres=None, obstacle=None, mesh=None,
                    contact_frames=("contact_1", "contact_2", "contact_3", "contact_4"),
                    tool_frame=None):
    """Replay a solved robot trajectory in Viser until interrupted.

    ``obstacle`` is (center, radius); ``mesh`` is an STL path in world frame.
    A finite ``--visualization-seconds`` is useful for unattended runs.
    """
    from horizon import viz

    states = np.asarray(trajectory)
    with viz.RobotScene(robot, urdf=urdf, host=getattr(options, "viewer_host", "127.0.0.1"),
                        port=options.viewer_port,
                        camera=((2.8, 2.2, 2.0), (0, 0, 0) if robot.nq != robot.nv else (0.7, 0, 0)),
                        legend="Blue: tool path and initial contacts · Orange: target · Red: obstacle") as scene:
        if scene.base_frame is not None:
            # Kyon's arm gripper and its feet at the start.
            tool_frame = tool_frame or "dagana_1_base"
            for i, point in enumerate(np.asarray(robot.framePositions(contact_frames, states[:, 0])).T):
                scene.marker(f"contact/{i}", point, color="contact", radius=.025)
        else:
            tool_frame = tool_frame or "tool"
        viz.replay(robot, states, dt, scene=scene,
                   markers={} if target is None else {"target": target},
                   paths=[tool_frame] if tool_frame else (),
                   spheres=collision_spheres,
                   meshes=[m for m in (obstacle, mesh) if m is not None],
                   seconds=options.visualization_seconds)
