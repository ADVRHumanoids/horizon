"""The structured OCP-QP wrapper (pyilqr.OcpQpSolver, HPIPM backend).

Equality-only problems are compared with a direct solve of the full KKT
system; problems with boxes, general inequalities and soft rows are checked
on their KKT conditions with the returned multipliers (stationarity, primal
feasibility, complementarity, signs), independently of the solver."""
import importlib.util
import os
import sys
import unittest

import numpy as np

if os.environ.get("HORIZON_PYILQR_EXTENSION"):
    spec = importlib.util.spec_from_file_location("horizon.solvers.pyilqr", os.environ["HORIZON_PYILQR_EXTENSION"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module

from horizon.solvers import pyilqr

HAVE_HPIPM = "hpipm" in pyilqr.availableOcpQpSolvers()
TOL = 1e-6


def spd(rng, n, scale=1.):
    m = rng.standard_normal((n, n))
    return scale * (m @ m.T / n + np.eye(n))


def random_qp(rng, N=6, nx=4, nu=2, ng=0, nbx=0, nbu=0, soft=0, x0=None, infeasible=False):
    """Random convex stage-wise QP, x0 fixed by an equality box. Hard
    constraints are centred on a known rollout (so the QP is feasible) unless
    `infeasible`, which moves the general rows away from it (for soft rows)."""
    x0 = np.zeros(nx) if x0 is None else np.asarray(x0, float)
    stages, x = [], x0
    for k in range(N + 1):
        s = pyilqr.OcpQpStage()
        n_u = nu if k < N else 0
        H = spd(rng, nx + n_u)
        s.Q, s.R, s.S = H[:nx, :nx], H[nx:, nx:], H[nx:, :nx]
        # a pull away from the rollout activates the constraints
        s.q, s.r = 3 * rng.standard_normal(nx), 3 * rng.standard_normal(n_u)
        u = .3 * rng.standard_normal(n_u)
        if k < N:
            s.A = np.eye(nx) + .1 * rng.standard_normal((nx, nx))
            s.B = rng.standard_normal((nx, n_u))
            s.b = .1 * rng.standard_normal(nx)
        else:
            s.A, s.B, s.b = np.zeros((0, nx)), np.zeros((0, 0)), np.zeros(0)

        def interval(value):
            lo, up = value - .1 - rng.random(value.size), value + .1 + rng.random(value.size)
            if value.size:
                lo[0] = -np.inf   # one-sided
            return lo, up

        if k == 0:
            s.idxbx, s.lbx, s.ubx = list(range(nx)), x0.copy(), x0.copy()
        elif nbx:
            s.idxbx = sorted(rng.choice(nx, nbx, replace=False).tolist())
            s.lbx, s.ubx = interval(x[s.idxbx])
        else:
            s.idxbx, s.lbx, s.ubx = [], np.zeros(0), np.zeros(0)
        if nbu and n_u:
            s.idxbu = sorted(rng.choice(n_u, min(nbu, n_u), replace=False).tolist())
            s.lbu, s.ubu = interval(u[s.idxbu])
        else:
            s.idxbu, s.lbu, s.ubu = [], np.zeros(0), np.zeros(0)
        C, D = rng.standard_normal((ng, nx)), rng.standard_normal((ng, n_u))
        lg, ug = interval(C @ x + D @ u)
        if infeasible and ng:
            # rows of the same stage that contradict each other
            C[1], D[1] = C[0], D[0]
            lg[0], ug[0] = -np.inf, C[0] @ x + D[0] @ u - 1
            lg[1], ug[1] = C[0] @ x + D[0] @ u + 1, np.inf
        s.C, s.D, s.lg, s.ug = C, D, lg, ug
        ns = min(soft, ng)
        s.soft = list(range(ns))
        s.Zl = s.Zu = np.full(ns, 1.)
        s.zl = s.zu = np.full(ns, 10.)
        stages.append(s)
        if k < N:
            x = s.A @ x + s.B @ u + s.b
    return stages


def kkt_reference(stages):
    """Solve an equality-only QP (dynamics, equality rows) through its KKT system."""
    N = len(stages) - 1
    nx = [s.Q.shape[0] for s in stages]
    nu = [s.R.shape[0] for s in stages]
    offx = np.cumsum([0] + [nx[k] + nu[k] for k in range(N + 1)])
    n = offx[-1]
    H = np.zeros((n, n))
    g = np.zeros(n)
    rows, rhs = [], []
    for k, s in enumerate(stages):
        ix = slice(offx[k], offx[k] + nx[k])
        iu = slice(offx[k] + nx[k], offx[k + 1])
        H[ix, ix] = s.Q
        H[iu, iu] = s.R
        H[iu, ix] = s.S
        H[ix, iu] = s.S.T
        g[ix], g[iu] = s.q, s.r
        if k < N:
            row = np.zeros((nx[k + 1], n))
            row[:, ix], row[:, iu] = s.A, s.B
            row[:, offx[k + 1]:offx[k + 1] + nx[k + 1]] = -np.eye(nx[k + 1])
            rows.append(row)
            rhs.append(-s.b)
        for i, j in enumerate(s.idxbx):
            assert s.lbx[i] == s.ubx[i]
            row = np.zeros((1, n))
            row[0, offx[k] + j] = 1
            rows.append(row)
            rhs.append([s.lbx[i]])
        if s.C.shape[0]:
            assert np.all(s.lg == s.ug)
            row = np.zeros((s.C.shape[0], n))
            row[:, ix], row[:, iu] = s.C, s.D
            rows.append(row)
            rhs.append(s.lg)
    G = np.vstack(rows)
    m = G.shape[0]
    K = np.block([[H, G.T], [G, np.zeros((m, m))]])
    z = np.linalg.solve(K, np.concatenate([-g, np.concatenate(rhs)]))
    x = [z[offx[k]:offx[k] + nx[k]] for k in range(N + 1)]
    u = [z[offx[k] + nx[k]:offx[k + 1]] for k in range(N + 1)]
    return x, u


def check_kkt(test, stages, res, tol=TOL):
    """KKT conditions of the solution with HPIPM's multipliers."""
    N = len(stages) - 1
    for k, s in enumerate(stages):
        x, u = np.asarray(res.x[k]), np.asarray(res.u[k])
        # stationarity in x and u: Hz + g + dyn' pi_k - pi_{k-1} + J' y = 0
        gx = s.Q @ x + s.S.T @ u + s.q
        gu = s.R @ u + s.S @ x + s.r
        if k < N:
            gx += s.A.T @ res.pi[k]
            gu += s.B.T @ res.pi[k]
            # dynamics
            np.testing.assert_allclose(res.x[k + 1], s.A @ x + s.B @ u + s.b, atol=tol)
        if k > 0:
            gx -= res.pi[k - 1]
        ng = s.C.shape[0]
        if ng:
            gx += s.C.T @ res.y[k]
            gu += s.D.T @ res.y[k]
        for i, j in enumerate(s.idxbx):
            gx[j] += res.yx[k][i]
        for i, j in enumerate(s.idxbu):
            gu[j] += res.yu[k][i]
        np.testing.assert_allclose(gx, 0, atol=tol, err_msg=f"stationarity x, stage {k}")
        np.testing.assert_allclose(gu, 0, atol=tol, err_msg=f"stationarity u, stage {k}")
        # feasibility, complementarity and signs
        def side(value, lo, up, y, sl=None, su=None):
            sl = np.zeros_like(value) if sl is None else sl
            su = np.zeros_like(value) if su is None else su
            test.assertTrue(np.all(value >= lo - sl - tol), f"lower bound, stage {k}")
            test.assertTrue(np.all(value <= up + su + tol), f"upper bound, stage {k}")
            pos, neg = np.maximum(y, 0), np.maximum(-y, 0)
            fin_up = np.isfinite(up)
            fin_lo = np.isfinite(lo)
            test.assertTrue(np.all(pos[~fin_up] < tol) and np.all(neg[~fin_lo] < tol), "multiplier of an open side")
            gap_up = np.where(fin_up, up + su - value, 0.)
            gap_lo = np.where(fin_lo, value - lo + sl, 0.)
            np.testing.assert_allclose(pos * gap_up, 0, atol=tol)
            np.testing.assert_allclose(neg * gap_lo, 0, atol=tol)
        if len(s.idxbx):
            side(x[s.idxbx], s.lbx, s.ubx, np.asarray(res.yx[k]))
        if len(s.idxbu):
            side(u[s.idxbu], s.lbu, s.ubu, np.asarray(res.yu[k]))
        if ng:
            sl, su = np.zeros(ng), np.zeros(ng)
            sl[s.soft], su[s.soft] = res.sl[k], res.su[k]
            test.assertTrue(np.all(sl >= -tol) and np.all(su >= -tol))
            side(s.C @ x + s.D @ u, s.lg, s.ug, np.asarray(res.y[k]), sl, su)
            # slack stationarity: z + Z s - lambda = 0, s * (slack multiplier) = 0
            y = np.asarray(res.y[k])[s.soft]
            lam_u, lam_l = np.maximum(y, 0), np.maximum(-y, 0)
            for i in range(len(s.soft)):
                for sv, lam, z, Z in ((res.sl[k][i], lam_l[i], s.zl[i], s.Zl[i]), (res.su[k][i], lam_u[i], s.zu[i], s.Zu[i])):
                    test.assertLessEqual(lam, z + Z * sv + tol)
                    if sv > tol:
                        test.assertAlmostEqual(lam, z + Z * sv, delta=1e-5)


@unittest.skipUnless(HAVE_HPIPM, "built without HORIZON_WITH_HPIPM")
class OcpQpHpipmTest(unittest.TestCase):
    def solver(self, **kw):
        settings = pyilqr.OcpQpSettings()
        settings.tolerance = 1e-10
        for k, v in kw.items():
            setattr(settings, k, v)
        return pyilqr.OcpQpSolver("hpipm", settings)

    def test_equality_only_matches_kkt(self):
        rng = np.random.default_rng(0)
        for ng in (0, 1):
            stages = random_qp(rng, x0=rng.standard_normal(4), ng=ng)
            for s in stages:
                s.lg = s.ug.copy()   # equality rows (the upper side is finite)
            res = self.solver().solve(stages)
            self.assertTrue(res.solved, res.message)
            x, u = kkt_reference(stages)
            for k in range(len(stages)):
                np.testing.assert_allclose(res.x[k], x[k], atol=1e-8)
                np.testing.assert_allclose(res.u[k], u[k], atol=1e-8)

    def test_inequalities_kkt(self):
        rng = np.random.default_rng(1)
        for trial in range(5):
            stages = random_qp(rng, x0=rng.standard_normal(4), ng=3, nbx=2, nbu=1)
            res = self.solver().solve(stages)
            self.assertTrue(res.solved, res.message)
            active = sum(int(np.sum(np.abs(y) > 1e-6)) for y in list(res.y) + list(res.yx) + list(res.yu))
            self.assertGreater(active, 0)
            check_kkt(self, stages, res)

    def test_soft_rows_kkt(self):
        rng = np.random.default_rng(2)
        stages = random_qp(rng, x0=rng.standard_normal(4), ng=3, soft=3, infeasible=True)
        res = self.solver().solve(stages)
        self.assertTrue(res.solved, res.message)
        check_kkt(self, stages, res)
        self.assertGreater(max(float(np.max(np.concatenate([res.sl[k], res.su[k]]))) for k in range(len(stages))), 1e-6)

    def test_warm_start_and_reuse(self):
        rng = np.random.default_rng(3)
        stages = random_qp(rng, x0=rng.standard_normal(4), ng=2, nbu=1)
        cold = self.solver().solve(stages)
        solver = self.solver(warm_start=True)
        first = solver.solve(stages)
        second = solver.solve(stages)
        self.assertTrue(second.solved)
        self.assertLessEqual(second.iterations, first.iterations)
        for k in range(len(stages)):
            np.testing.assert_allclose(second.x[k], cold.x[k], atol=1e-7)
        # different dimensions reallocate
        other = random_qp(rng, N=3, nx=3, nu=1, x0=np.zeros(3))
        self.assertTrue(solver.solve(other).solved)

    def test_bad_sizes(self):
        rng = np.random.default_rng(4)
        stages = random_qp(rng, x0=np.zeros(4))
        stages[2].b = np.zeros(3)
        with self.assertRaises(ValueError):
            self.solver().solve(stages)


if __name__ == "__main__":
    unittest.main()
