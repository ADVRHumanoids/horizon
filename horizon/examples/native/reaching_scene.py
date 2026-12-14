"""Scene, geometry and feasibility checks shared by the Kyon reaching tools.

The reaching benchmark (``reaching_benchmark.py``) and the single-node
inverse-kinematics solvers (``single_node_ik.py``) pose the same problem: the
left gripper reaches a target with the feet fixed, in a scene of primitive
obstacles over a ground plane, avoiding self-collision, the environment and
tipping. This module holds what both build on: the cases, the collision
geometry, the SDF and the clearance / stability expressions.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "cpp"
URDF = ROOT / "tests/data/kyon_full_spheres.urdf"
POLICY = ROOT / "tests/data/kyon_full_disabled_collisions.json"
TOOL = "dagana_1_base"
FEET = [f"contact_{i}" for i in range(1, 5)]
ARM_LINKS = ("shoulder", "elbow", "wrist", "dagana")
# Environment blacklist: the lower legs and feet stand on the ground plane.
GROUND_LINKS = tuple(f"knee_pitch_{i}_link" for i in range(1, 5)) + tuple(FEET)

SELF_MARGIN, ENV_MARGIN, COM_MARGIN = .02, .03, .05
# Self clearances are aggregated per link pair by a smooth minimum (KS):
# 3234 sphere pairs per node as hard constraints exhaust IPOPT's linear solver
# (MUMPS asked for 8.6 GB). KS never exceeds the minimum and underestimates
# it by at most log(pairs)/KS_SHARPNESS (2 cm for 81 pairs), usually far less.
KS_SHARPNESS = 200.
# Soft collisions (Kokkos batched cost): .5 w sum(s softplus((margin-d)/s))^2.
COLLISION_WEIGHT, SMOOTHING = 1e4, .005
# Regularization of the redundant directions: joint velocity (effort) and
# joint posture towards the start, both per node.
EFFORT_WEIGHT, POSTURE_WEIGHT = .5, 1.

# 6D targets: the orientation residual is log3(R_target^T R_tool) [rad] scaled
# to meters (ROTATION_SCALE m per rad), next to the position error; a target
# counts as reached within REACHED_ANGLE (and the position tolerance).
ROTATION_SCALE = .2
REACHED_ANGLE = np.deg2rad(5.)


def target_vector(case, pose=False):
    """The target parameter's value: position, or position and orientation (7)."""
    if not pose:
        return np.asarray(case.target, float)
    if case.orientation is None:
        raise ValueError("this case has no target orientation (pose targets need a dataset: reaching_dataset.py)")
    return np.r_[np.asarray(case.target, float), np.asarray(case.orientation, float)]


def tool_residual(robot, q, target, pose=False):
    """Tool error in meters: position (3), or position and scaled orientation (6)."""
    import casadi as cs
    if not pose:
        return robot.framePositions([TOOL], q)[:, 0] - target
    error = robot.framePoseError(TOOL, q, target)
    return cs.vertcat(error[:3], ROTATION_SCALE*error[3:])


def tool_errors(robot, q, target):
    """(position error [m], orientation error [rad] or None) of configuration q;
    target has 3 or 7 entries."""
    target = np.asarray(target, float).ravel()
    if target.size == 3:
        tool = np.asarray(robot.framePositions([TOOL], q)).ravel()
        return float(np.linalg.norm(tool - target)), None
    error = np.asarray(robot.framePoseError(TOOL, q, target)).ravel()
    return float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))


# ---------------------------------------------------------------- scenes ---
@dataclass
class Case:
    target: tuple
    obstacles: list = field(default_factory=list)  # (kind, kwargs) for horizon.collision
    reachable: bool = True
    note: str = ""
    start: str = "ready"  # or "folded": arms crossed, elbows 3 cm apart
    template: str = ""    # generated cases (reaching_dataset.py): the curated case they perturb
    # Tool orientation of a 6D target, quaternion (x, y, z, w) in world frame;
    # datasets store the witness's (reachable by construction).
    orientation: tuple = None


def start_configuration(robot, start):
    """'ready': arms forward and apart (6.6 cm minimum arm clearance);
    'folded': standing_configuration(collision_free=True), arms crossed."""
    from horizon.examples.native.support import standing_configuration
    if start == "folded":
        return standing_configuration(robot, collision_free=True)
    q = standing_configuration(robot, collision_free=False)
    for arm, sign in ((1, 1), (2, -1)):
        q[robot.joint_iq(f"shoulder_yaw_{arm}")] = 0.
        q[robot.joint_iq(f"shoulder_pitch_{arm}")] = sign*1.
    return q


def _box(lower, upper):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    return ("Box", dict(center=(lower+upper)/2, size=upper-lower))


CASES = {
    "free_near": Case((.55, .05, .85), note="short move, free space"),
    "folded_near": Case((.55, .05, .85), start="folded", note="free_near from crossed arms"),
    "free_floor": Case((.75, -.02, .15), note="pick from the floor in front (lesson 11)"),
    "free_high": Case((.5, .2, 1.6), note="reach up"),
    "side": Case((.1, .85, .7), note="lateral reach, CoM margin likely active"),
    "behind": Case((-.5, .45, .9), note="reach behind the shoulder"),
    "table_far": Case((.95, 0., .85), [_box((.6, -.5, 0.), (1.3, .5, .7))],
                      note="far across a table top, stability-limited"),
    "shelf_slot": Case((.85, .05, .67), [_box((.65, -.4, .45), (1.05, .4, .5)),
                                        _box((.65, -.4, .85), (1.05, .4, .9)),
                                        _box((1.05, -.4, 0.), (1.1, .4, 1.2))],
                       note="into a 35 cm shelf slot"),
    # The pillar starts 7 cm from the gripper (at x = .6 the start pose was in collision).
    "pillar": Case((.95, .25, .9), [("Cylinder", dict(center=(.72, .2, .8), radius=.07, length=1.6))],
                   note="behind a pillar on the direct route"),
    # The bar clears the pelvis by 7.5 cm at the start (5 mm at x = .55).
    "under_bar": Case((.9, 0., .4), [_box((.62, -.8, .75), (.72, .8, .85))],
                      note="dip under a horizontal bar"),
    "unreachable": Case((1.6, 0., .9), reachable=False, note="beyond reach: least squares"),
}


def _sdf(case):
    from horizon import collision
    objects = [collision.Box(center=(0., 0., -.25), size=(6., 6., .5))]  # ground
    objects += [getattr(collision, kind)(**kwargs) for kind, kwargs in case.obstacles]
    return collision.build_sdf(objects, bounds=((-1.4, -1.6, -.3), (2.2, 1.6, 2.2)), voxel_size=.02)


def _geometry(robot):
    from horizon.collision import CollisionSpheres, self_collision_pairs
    full = CollisionSpheres.from_urdf(URDF)
    # Environment: every sphere but the lower legs and feet, which stand on the
    # ground plane (part of the scene SDF). Self pairs keep those between an arm and another body part: the legs and
    # pelvis cannot reach each other with fixed feet, and joint limits keep an
    # arm clear of itself (its elbow and wrist spheres start 1 cm apart).
    upper = full.excluding(GROUND_LINKS)

    def part(link):
        if link.startswith(ARM_LINKS):
            return "arm_1" if "_1" in link else "arm_2"
        return link

    pairs = [(i, j) for i, j in self_collision_pairs(full, disabled_pairs=POLICY)
             if part(full.spheres[i][0]).startswith("arm") | part(full.spheres[j][0]).startswith("arm")
             and part(full.spheres[i][0]) != part(full.spheres[j][0])]
    return full, upper, pairs


def _self_clearance(robot, q, geometry, pairs):
    from horizon.collision import _clearance
    return _clearance(robot, q, geometry, pairs, None, ("benchmark_self", tuple(pairs)))


def _link_groups(geometry, pairs):
    groups = {}
    for index, (i, j) in enumerate(pairs):
        groups.setdefault(tuple(sorted((geometry.spheres[i][0], geometry.spheres[j][0]))), []).append(index)
    return list(groups.values())


def _soft_minimum(values, groups, sharpness=KS_SHARPNESS):
    """Per-group smooth minimum -log(sum(exp(-k d)))/k, shifted by the exact
    minimum for numerical range (the shift's derivative cancels)."""
    import casadi as cs
    result = []
    for group in groups:
        d = values[group]
        m = cs.mmin(d)
        result.append(m - cs.log(cs.sum1(cs.exp(-sharpness*(d - m))))/sharpness)
    return cs.vertcat(*result)


def _support(robot, q0):
    """CoM xy constraints A c <= b: the feet rectangle shrunk by COM_MARGIN."""
    feet = np.asarray(robot.framePositions(FEET, q0))[:2]
    lower, upper = feet.min(axis=1), feet.max(axis=1)
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
    b = np.r_[upper[0], -lower[0], upper[1], -lower[1]]
    return A, b



def obstacle_meshes(case):
    """The case's obstacles as trimesh meshes, in world frame."""
    import trimesh
    meshes = []
    for kind, kwargs in case.obstacles:
        translation = trimesh.transformations.translation_matrix(kwargs["center"])
        if kind == "Box":
            meshes.append(trimesh.creation.box(extents=kwargs["size"], transform=translation))
        elif kind == "Cylinder":
            meshes.append(trimesh.creation.cylinder(radius=kwargs["radius"], height=kwargs["length"],
                                                    transform=translation))
        else:
            raise ValueError(f"no mesh for obstacle kind {kind!r}")
    return meshes


def make_scene(robot, case, q0):
    """Everything a reaching problem needs besides its transcription: collision
    spheres and pairs, the scene SDF, the feet to hold and the support polygon."""
    full, upper, pairs = _geometry(robot)
    return dict(q0=q0, full=full, upper=upper, pairs=pairs, sdf=_sdf(case),
                feet0=np.asarray(robot.framePositions(FEET, q0)).T, support=_support(robot, q0))


def pose_metrics(robot, scene, configurations):
    """Worst-case feasibility over configurations (columns): environment and
    self clearance and CoM margin (negative: violated), foot drift and joint
    limit excess."""
    from horizon.collision import environment_collision
    A, b = scene["support"]
    columns = np.asarray(configurations).reshape(robot.nq, -1).T
    lower, upper = robot.lower_position_limit, robot.upper_position_limit
    finite = np.isfinite(lower) & np.isfinite(upper)
    return dict(
        env=float(min(np.min(environment_collision(robot, p, scene["upper"], scene["sdf"])) for p in columns)),
        self=float(min(np.min(_self_clearance(robot, p, scene["full"], scene["pairs"])) for p in columns)),
        com=float(min(np.min(b - A @ np.asarray(robot.comPosition(p)).ravel()[:2]) for p in columns)),
        feet=float(max(np.max(np.linalg.norm(np.asarray(robot.framePositions(FEET, p)).T - scene["feet0"],
                                              axis=1)) for p in columns)),
        limits=float(max(0., np.max(np.maximum(lower[finite] - columns[:, finite],
                                               columns[:, finite] - upper[finite])))))
