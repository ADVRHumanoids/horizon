"""Native robot API, including torque-to-acceleration/contact-force models."""
import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import casadi as cs
import numpy as np

from horizon.problem import Problem
from horizon.solvers import pyilqr
from horizon.solvers.native_model import NativeModel

URDF = '''<robot name="native_contact_test">
<link name="world"/>
<link name="body"><inertial><mass value="2"/><origin xyz="0 0 0"/>
<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="base" type="floating"><parent link="world"/><child link="body"/></joint>
</robot>'''


@unittest.skipUnless(hasattr(pyilqr, "PinocchioModel"), "Requires native Pinocchio")
class NativeRobotTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="native-robot-test-")
        self.path = Path(self.temporary.name) / "robot.urdf"
        self.path.write_text(URDF)
        self.robot = pyilqr.PinocchioModel(str(self.path))

    def tearDown(self):
        self.temporary.cleanup()

    def test_factories_metadata_and_independent_values(self):
        import pinocchio as pin
        robot = self.robot
        model = pin.buildModelFromUrdf(str(self.path))
        data = model.createData()
        q = pin.integrate(model, robot.configuration_space.neutral(), np.linspace(-.2, .3, robot.nv))
        v = np.linspace(-.1, .2, robot.nv)
        a = np.linspace(.3, -.2, robot.nv)
        tau = np.linspace(-2, 1, robot.nv)
        np.testing.assert_allclose(robot.rnea().evaluate(np.r_[q, v, a]), pin.rnea(model, data, q, v, a), atol=1e-12)
        np.testing.assert_allclose(robot.aba().evaluate(np.r_[q, v, tau]), pin.aba(model, data, q, v, tau), atol=1e-12)
        np.testing.assert_allclose(robot.crba().evaluate(q).reshape(robot.nv, robot.nv, order="F"), pin.crba(model, data, q), atol=1e-12)
        pin.centerOfMass(model, data, q, v, a)
        np.testing.assert_allclose(robot.centerOfMass().evaluate(np.r_[q, v, a]), np.r_[data.com[0], data.vcom[0], data.acom[0]], atol=1e-12)
        for reference in (pyilqr.LOCAL, pyilqr.WORLD, pyilqr.LOCAL_WORLD_ALIGNED):
            expected = pin.computeFrameJacobian(model, data, q, model.getFrameId("body"), pin.ReferenceFrame(int(reference.value)))
            np.testing.assert_allclose(robot.jacobian("body", reference).evaluate(q).reshape(6, robot.nv, order="F"), expected, atol=1e-12)
        self.assertEqual(robot.mass, 2.)
        self.assertEqual(robot.joint_nq("base"), robot.nq)
        self.assertEqual(robot.joint_nv("base"), robot.nv)
        self.assertEqual(robot.joint_iq("base"), 0)
        self.assertEqual(robot.joint_iv("base"), 0)
        self.assertIn("base", robot.joint_names)
        self.assertEqual(robot.velocity_limits.shape, (robot.nv,))
        self.assertEqual(robot.effort_limits.shape, (robot.nv,))
        for name in ("integrate", "qdot", "difference", "massMatrix", "forwardDynamics", "gravity", "nonlinearEffects",
                     "kineticEnergy", "potentialEnergy", "comPosition", "comVelocity", "comAcceleration",
                     "centroidalMomentum", "computeCentroidalDynamics", "centroidalDynamics", "ccrba", "centroidalMap"):
            self.assertGreater(getattr(robot, name)().outputSize(), 0)
        for name in ("fk", "framePose", "framePoseError", "frameVelocity", "frameAcceleration", "frameSpatialAcceleration"):
            self.assertGreater(getattr(robot, name)("body").outputSize(), 0)
        with self.assertRaises(ValueError):
            robot.joint_iv("missing")
        with self.assertRaises(ValueError):
            robot.contactDynamics([pyilqr.Contact("body", 2)])
        with self.assertRaises(ValueError):
            robot.contactDynamics(["body"], actuation_matrix=np.zeros((1, 2)))

    def test_contact_graph_both_backends_repeated_solves_and_force_outputs(self):
        robot = self.robot
        nv, nq, N = robot.nv, robot.nq, 3
        q0 = robot.configuration_space.neutral()
        actuation = np.eye(nv)[:, :3]
        contact = pyilqr.Contact("body", 6)
        h = robot.rnea().evaluate(np.r_[q0, np.zeros(2 * nv)])
        for backend in ("ilqr", "ipopt"):
            with self.subTest(backend=backend):
                problem = Problem(N, abstract_casadi_type=cs.MX, thread_map_num=2)
                q = problem.createStateVariable("q", nq)
                v = problem.createStateVariable("v", nv)
                tau = problem.createInputVariable("tau", 3)
                target = problem.createParameter("force_target", 6)
                target.assign(h)
                problem.setDt(.05)
                problem.setInitialState(np.r_[q0, np.zeros(nv)])
                q.setInitialGuess(q0)
                v.setInitialGuess(np.zeros(nv))
                tau.setInitialGuess(np.zeros(3))
                space = pyilqr.ProductSpace([robot.configuration_space, pyilqr.EuclideanSpace(nv)])
                model = NativeModel(problem, state_space=space)
                fd_function = robot.contactDynamics([contact], actuation_matrix=actuation)
                fd = model.addNative("contacts", fd_function)
                response = fd(cs.vertcat(q, v, tau))
                acceleration, force = response[:nv], response[nv:]
                step = model.addNative("step", robot.integrate())
                model.setDynamics(cs.vertcat(step(cs.vertcat(q, model.dt*v + .5*model.dt**2*acceleration)),
                                             v + model.dt*acceleration))
                model.createIntermediateResidual("effort", .1*tau)
                model.createIntermediateResidual("force_tracking", .2*(force-target))
                solver = model.make_solver(backend, {
                    "ilqr.n_threads": 2, "ilqr.max_iter": 25,
                    "ilqr.merit_der_threshold": 1e-12, "ilqr.huu_reg": 0.,
                    "ipopt.tol": 1e-10, "ipopt.print_level": 0, "print_time": False})
                if backend == "ilqr":
                    solver.set_iteration_callback(lambda result: True)
                del model, fd, step
                gc.collect()
                for offset in (np.array([1., 2., -3.]), np.array([-2., .5, 1.])):
                    target_value = h + np.r_[offset, np.zeros(3)]
                    target.assign(target_value)
                    with patch.object(pyilqr.Function, "evaluate", side_effect=AssertionError("Python robot callback")):
                        self.assertTrue(solver.solve())
                    solution = solver.getSolutionDict()
                    np.testing.assert_allclose(solution["tau"], np.tile(-.8*offset[:, None], (1, N)), atol=2e-7)
                    np.testing.assert_allclose(solution["q"], np.tile(q0[:, None], (1, N+1)), atol=1e-9)
                    np.testing.assert_allclose(solution["v"], 0., atol=1e-9)
                    for k in range(N):
                        result = fd_function.evaluate(np.r_[solution["q"][:, k], solution["v"][:, k], solution["tau"][:, k]])
                        np.testing.assert_allclose(result[:nv], 0., atol=1e-10)
                        np.testing.assert_allclose(result[nv:], h-actuation@solution["tau"][:, k], atol=1e-9)

    def test_spot_difference_jacobian(self):
        import pinocchio as pin
        path = Path(__file__).resolve().parents[1] / "examples/urdf/spot.urdf"
        robot = pyilqr.PinocchioModel(str(path))
        model = pin.buildModelFromUrdf(str(path))
        function = robot.difference()
        random = np.random.default_rng(42)
        epsilon = 1e-6
        for trial in range(3):
            configurations = [pin.integrate(model, robot.configuration_space.neutral(),
                                            random.normal(0, .3, robot.nv))
                              for _ in range(2)]
            z = np.concatenate(configurations)
            jacobian = function.jacobian(z)
            for argument in range(2):
                for column in range(robot.nv):
                    with self.subTest(trial=trial, argument=argument, column=column):
                        direction = np.zeros(robot.nv)
                        direction[column] = epsilon
                        plus, minus = z.copy(), z.copy()
                        section = slice(argument * robot.nq, (argument + 1) * robot.nq)
                        plus[section] = pin.integrate(model, configurations[argument], direction)
                        minus[section] = pin.integrate(model, configurations[argument], -direction)
                        numerical = (function.evaluate(plus) - function.evaluate(minus)) / (2 * epsilon)
                        tangent = (plus[section] - minus[section]) / (2 * epsilon)
                        np.testing.assert_allclose(jacobian[:, section] @ tangent,
                                                   numerical, atol=2e-6, rtol=1e-6)

    def test_spot_contact_activation_matches_symbolic_kkt(self):
        try:
            import casadi_kin_dyn  # noqa: F401
        except ImportError:
            self.skipTest("Requires casadi_kin_dyn")
        from horizon.examples.native import spot_contact_motions as example
        path = Path(__file__).resolve().parents[1] / "examples/urdf/spot.urdf"
        native, symbolic = example.NativeModel(path), example.SymbolicModel(path)
        rng = np.random.default_rng(3)
        q = native.robot.integrate(example._initial_configuration(native), .1*rng.standard_normal(native.nv))
        v, tau = rng.standard_normal(native.nv), rng.standard_normal(native.na)
        for activation in (np.ones(4), np.zeros(4), np.array([1., 0., 1., 0.]), np.array([1., .3, 0., 1.])):
            for gain in (0., 20.):
                with self.subTest(activation=activation, gain=gain):
                    a, f = native.contact_dynamics(q, v, tau, activation, gain)
                    a_ref, f_ref = symbolic.contact_dynamics(q, v, tau, activation, gain)
                    np.testing.assert_allclose(a, np.ravel(a_ref), atol=1e-8)
                    np.testing.assert_allclose(f, np.ravel(f_ref), atol=1e-7)
                    detached = np.repeat(activation == 0, 3)
                    np.testing.assert_array_equal(f[detached], 0.)
        with self.assertRaises(ValueError):
            native.robot.contactDynamics(q, v, tau, example.CONTACTS, velocity_gain=-1.)

    def test_spot_inverse_dynamics_contact_jacobians(self):
        import pinocchio as pin
        path = Path(__file__).resolve().parents[1] / "examples/urdf/spot.urdf"
        robot = pyilqr.PinocchioModel(str(path))
        model = pin.buildModelFromUrdf(str(path))
        frames = ("lf_foot", "rf_foot", "lh_foot", "rh_foot")
        random = np.random.default_rng(42)
        epsilon = 1e-6
        for dimension in (3, 6):
            function = robot.inverseDynamics([pyilqr.Contact(frame, dimension) for frame in frames])
            for trial in range(3):
                with self.subTest(dimension=dimension, trial=trial):
                    q = pin.integrate(model, robot.configuration_space.neutral(),
                                      random.normal(0, .3, robot.nv))
                    z = np.r_[q, random.normal(0, .3, 2 * robot.nv),
                              random.normal(0, 40, dimension * len(frames))]
                    function.evaluate(z)
                    jacobian = function.jacobian(z)
                    for column in range(robot.nv):
                        direction = np.zeros(robot.nv)
                        direction[column] = epsilon
                        plus, minus = z.copy(), z.copy()
                        plus[:robot.nq] = pin.integrate(model, q, direction)
                        minus[:robot.nq] = pin.integrate(model, q, -direction)
                        numerical = (function.evaluate(plus) - function.evaluate(minus)) / (2 * epsilon)
                        tangent = (plus[:robot.nq] - minus[:robot.nq]) / (2 * epsilon)
                        np.testing.assert_allclose(jacobian[:, :robot.nq] @ tangent,
                                                   numerical, atol=2e-6, rtol=1e-6)
                    for column in range(robot.nq, len(z)):
                        plus, minus = z.copy(), z.copy()
                        plus[column] += epsilon
                        minus[column] -= epsilon
                        numerical = (function.evaluate(plus) - function.evaluate(minus)) / (2 * epsilon)
                        np.testing.assert_allclose(jacobian[:, column], numerical,
                                                   atol=2e-6, rtol=1e-6)

    def test_multiple_floating_base_point_contacts(self):
        import pinocchio as pin
        from horizon.examples.native_pinocchio_support import initial_configuration
        path = Path(__file__).resolve().parents[1] / "cpp/tests/data/kyon_full_spheres.urdf"
        if not path.is_file():
            self.skipTest("Requires the Kyon fixture")
        robot = pyilqr.PinocchioModel(str(path))
        reference = pin.buildModelFromUrdf(str(path))
        data = reference.createData()
        q = initial_configuration(path, robot)
        S = np.eye(robot.nv)[:, 6:]
        contacts = [f"contact_{i}" for i in range(1, 5)]
        fd = robot.contactDynamics(contacts, actuation_matrix=S)
        v = np.linspace(-.01, .02, robot.nv)
        tau = np.linspace(-1., 2., S.shape[1])
        z = np.r_[q, v, tau]
        result = fd.evaluate(z)
        acceleration, forces = result[:robot.nv], result[robot.nv:]
        pin.forwardKinematics(reference, data, q, v, acceleration)
        pin.updateFramePlacements(reference, data)
        for frame in contacts:
            constraint = pin.getFrameClassicalAcceleration(reference, data, reference.getFrameId(frame), pin.LOCAL_WORLD_ALIGNED).linear
            np.testing.assert_allclose(constraint, 0., atol=1e-9)
        inverse = robot.inverseDynamics(contacts)
        np.testing.assert_allclose(inverse.evaluate(np.r_[q, v, acceleration, forces]), S@tau, atol=1e-8)
        jac = fd.jacobian(z)
        eps = 1e-6
        for k in (0, 5, 8, 15):
            direction = np.zeros(robot.nv); direction[k] = eps
            plus, minus = z.copy(), z.copy()
            plus[:robot.nq] = pin.integrate(reference, q, direction)
            minus[:robot.nq] = pin.integrate(reference, q, -direction)
            numerical = (fd.evaluate(plus)-fd.evaluate(minus))/(2*eps)
            projected = jac[:, :robot.nq]@((plus[:robot.nq]-minus[:robot.nq])/(2*eps))
            np.testing.assert_allclose(projected, numerical, atol=2e-6, rtol=1e-6)
