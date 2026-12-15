"""Device (Kokkos) terms for IPOPT: the same function iLQR evaluates.

iLQR consumes a device cost natively (batched, in tangent coordinates);
IPOPT sees it through DeviceCostCallback, a CasADi callback with exact
values, coordinate gradients and the same Gauss-Newton Hessians.
"""
import casadi as cs
import numpy as np


def difference_jacobian(robot, q):
    """d difference(q, q')/dq' at q' = q (nv x nq), from the native difference."""
    function = getattr(robot, "_difference_function", None)
    if function is None:
        neutral = robot.configuration_space.neutral()
        robot.difference(neutral, neutral)
        function = robot._difference_function = next(
            f for key, f in robot._functions.items() if key[0] == "difference")
    return np.asarray(function.native.jacobian(np.r_[q, q]))[:, robot.nq:]


class DeviceCostCallback:
    """A device cost over n nodes as one scalar CasADi function of the
    stacked configurations (nq x n, column-major): one batched evaluation for
    all nodes, the sum of scales[k] * cost(q_k). The cost returns tangent
    gradients and Gauss-Newton Hessians; with D(q) = d difference(q, q')/dq'
    at q' = q, the coordinate gradient is g D and the Hessian D' H D, on a
    block-diagonal pattern."""

    def __init__(self, cost, robot, name, scales):
        self.cost, self.robot = cost, robot
        self._floating = robot.nq != robot.nv  # a quaternion at q[3:7]
        self._state_size = cost.state_size()
        self.scales = np.asarray(scales, float)
        self.nq, self.nv, self.n = robot.nq, robot.nv, len(scales)
        self._rows, self._cols = np.triu_indices(self.nv)
        self._cache = (None, None, None)
        size, node = self.nq*self.n, self
        self._hessian, self._zero = (None, None), cs.DM(size, 1)
        block = cs.Sparsity.dense(self.nq, self.nq)
        hessian_pattern = cs.diagcat(*[block]*self.n)

        class Value(cs.Callback):
            def __init__(self):
                cs.Callback.__init__(self)
                self.construct(name, {"enable_fd": False})
            def get_n_in(self): return 1
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return cs.Sparsity.dense(size, 1)
            def get_sparsity_out(self, i): return cs.Sparsity.dense(1, 1)
            def eval(self, args): return [node._evaluate(args[0], 0)[0]]
            def has_jacobian(self): return True
            def get_jacobian(self, jname, inames, onames, opts):
                self._jacobian = Gradient(jname)
                return self._jacobian

        class Gradient(cs.Callback):  # inputs Q, f; output df/dQ (1 x size)
            def __init__(self, jname):
                cs.Callback.__init__(self)
                self.construct(jname, {"enable_fd": False})
            def get_n_in(self): return 2
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return cs.Sparsity.dense(size, 1) if i == 0 else cs.Sparsity.dense(1, 1)
            def get_sparsity_out(self, i): return cs.Sparsity.dense(1, size)
            def eval(self, args): return [node._evaluate(args[0], 1)[1]]
            # CasADi takes the Hessian's pattern from this, not from Hessian's
            # outputs: without it the configuration block of the NLP Hessian is dense
            def has_jac_sparsity(self, oind, iind): return True
            def get_jac_sparsity(self, oind, iind, symmetric):
                return hessian_pattern if iind == 0 else cs.Sparsity(size, 1)
            def has_jacobian(self): return True
            def get_jacobian(self, jname, inames, onames, opts):
                self._hessian = Hessian(jname)
                return self._hessian

        class Hessian(cs.Callback):  # inputs Q, f, g; outputs dg/dQ (block diagonal), dg/df
            def __init__(self, jname):
                cs.Callback.__init__(self)
                self.construct(jname, {"enable_fd": False})
            def get_n_in(self): return 3
            def get_n_out(self): return 2
            def get_sparsity_in(self, i):
                return [cs.Sparsity.dense(size, 1), cs.Sparsity.dense(1, 1), cs.Sparsity.dense(1, size)][i]
            def get_sparsity_out(self, i): return hessian_pattern if i == 0 else cs.Sparsity(size, 1)
            def eval(self, args):
                # CasADi calls this once per derivative seed batch: assemble once per point
                key = np.asarray(args[0]).tobytes()
                if node._hessian[0] != key:
                    node._hessian = (key, cs.DM(hessian_pattern, node._evaluate(args[0], 2)[2]))
                return [node._hessian[1], node._zero]

        self.function = Value()

    def _evaluate(self, Q, derivatives):
        """derivatives: 0 value, 1 and the gradient, 2 and the Hessian blocks."""
        Q = np.asarray(Q, float).reshape(self.n, self.nq).T.copy()  # one column per node
        key = Q.tobytes()
        if self._cache[0] == key and self._cache[1] >= derivatives:
            return self._cache[2]
        norms = np.linalg.norm(Q[3:7], axis=0) if self._floating else np.ones(Q.shape[1])
        if self._floating:
            # Iterates need not keep the quaternion unit: evaluate at the
            # normalized configuration and chain through the normalization.
            Q[3:7] /= norms
        states = Q
        if self._state_size > self.nq:  # the cost reads q from a longer state
            states = np.zeros((self._state_size, Q.shape[1]))
            states[:self.nq] = Q
        if not derivatives:
            values = self.cost.evaluate(states, False)[0]
            result = (float(self.scales @ np.asarray(values).reshape(-1)),)
        else:
            values, gradients, hessians = self.cost.evaluate(states, True)
            value = float(self.scales @ np.asarray(values).reshape(-1))
            D = self._chain(Q, norms)  # n x nv x nq
            gradient = ((self.scales*np.asarray(gradients)).T[:, None, :] @ D).reshape(1, -1)
            result = (value, gradient)
            if derivatives > 1:
                H = np.zeros((self.n, self.nv, self.nv))
                H[:, self._rows, self._cols] = (self.scales*np.asarray(hessians)).T
                H += np.triu(H, 1).transpose(0, 2, 1)
                blocks = D.transpose(0, 2, 1) @ H @ D  # D'HD per node, symmetric: row- or column-major alike
                result += (blocks.reshape(-1),)
        self._cache = (key, derivatives, result)
        return result

    def _chain(self, Q, norms):
        """Per node, d difference(q, q')/dq' chained through the quaternion
        normalization; shared by the costs of one robot at one point."""
        key = Q.tobytes() + norms.tobytes()
        cached = getattr(self.robot, "_chain_cache", (None, None))
        if cached[0] != key:
            Ds = []
            for k in range(Q.shape[1]):
                q = Q[:, k]
                D = difference_jacobian(self.robot, q)
                if self._floating:
                    D[:, 3:7] = D[:, 3:7] @ ((np.eye(4) - np.outer(q[3:7], q[3:7]))/norms[k])
                Ds.append(D)
            cached = self.robot._chain_cache = (key, np.stack(Ds))
        return cached[1]
