"""Problem skeletons: variables, dynamics and the initial state, nothing more.

A template never adds costs, constraints or bounds on its own: limits are
arguments, and every term stays in the script that states the task. The
result is an ordinary Problem (``print(problem.summary())`` lists it all).
"""
from typing import NamedTuple

import casadi as cs
import numpy as np

from horizon.problem import Problem


class Kinematic(NamedTuple):
    problem: Problem
    q: object
    v: object


class ContactDynamics(NamedTuple):
    problem: Problem
    q: object
    v: object
    tau: object
    forces: object          # contact forces (3 per contact), an expression of q, v, tau
    acceleration: object    # generalized acceleration, an expression of q, v, tau


def _problem(nodes, dt):
    problem = Problem(N=nodes, abstract_casadi_type=cs.MX)
    problem.setDt(dt)
    return problem


def kinematic(robot, nodes, dt, q0, *, joint_limits=False, velocity_limit=None):
    """Configuration q (state) driven by velocity v (input): q+ = q (+) dt v.

    joint_limits=True bounds q by the URDF limits; velocity_limit bounds every
    entry of v. Bounds then need problem.enforce_bounds(...).
    """
    problem = _problem(nodes, dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createInputVariable("v", robot.nv)
    if joint_limits:
        q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    if velocity_limit is not None:
        limit = np.broadcast_to(np.asarray(velocity_limit, float), (robot.nv,))
        v.setBounds(-limit, limit)
    problem.setInitialState(np.asarray(q0, float))
    q.setInitialGuess(q0)
    problem.setDiscreteDynamics(robot.integrate(q, problem.getDt() * v))
    return Kinematic(problem, q, v)


def contact_dynamics(robot, nodes, dt, q0, contacts, *, actuation=None, tau0=None, v0=None):
    """Rigid contacts held fixed, joint torques as input.

    State (q, v), input tau; the constrained forward dynamics give the
    acceleration and the contact forces; a semi-implicit step:
    q+ = q (+) (dt v + dt^2/2 a), v+ = v + dt a. actuation maps tau to
    generalized forces (default: every joint but a floating base).
    """
    problem = _problem(nodes, dt)
    if actuation is None:
        actuation = np.eye(robot.nv)[:, 6:] if robot.nq != robot.nv else np.eye(robot.nv)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createStateVariable("v", robot.nv)
    tau = problem.createInputVariable("tau", actuation.shape[1])
    v0 = np.zeros(robot.nv) if v0 is None else np.asarray(v0, float)
    problem.setInitialState(np.r_[np.asarray(q0, float), v0])
    q.setInitialGuess(q0)
    v.setInitialGuess(v0)
    if tau0 is not None:
        tau.setInitialGuess(tau0)
    acceleration, forces = robot.contactDynamics(q, v, tau, list(contacts), actuation_matrix=actuation)
    step = problem.getDt()
    problem.setDiscreteDynamics(cs.vertcat(robot.integrate(q, step * v + .5 * step ** 2 * acceleration),
                                           v + step * acceleration))
    return ContactDynamics(problem, q, v, tau, forces, acceleration)


def friction_pyramid(forces, mu):
    """Linearized friction cones, g >= 0 row-wise: per contact
    mu fz -+ fx, mu fz -+ fy and fz (5 rows); forces holds 3 per contact."""
    rows = []
    for i in range(forces.shape[0] // 3):
        fx, fy, fz = forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]
        rows += [mu * fz - fx, mu * fz + fx, mu * fz - fy, mu * fz + fy, fz]
    return cs.vertcat(*rows)
