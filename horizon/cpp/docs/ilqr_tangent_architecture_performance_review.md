# Horizon iLQR Tangent-Space Plan: Architecture and Performance Review

**Repository:** [ADVRHumanoids/horizon](https://github.com/ADVRHumanoids/horizon)  
**Branch:** `ilqr_function_manager`  
**Reviewed commit:** `2f83f019a1beb525bda6c133e754272370bee43e`  
**Plan:** [`PLAN.md`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/PLAN.md)  
**Review date:** 2026-11-21  
**Method:** Source review and examination of repository-reported benchmarks. No independent compilation or test run was performed.

## 1. Executive summary

The plan's core direction is sound: preserve trajectory storage coordinates, make tangent derivatives the solver's primary representation, use Pinocchio's native analytical derivatives, compile CasADi derivatives in perturbation coordinates, and retain correct multiple-shooting defect transport. Most principal interfaces and algorithms are implemented.

However, equal native Pinocchio and CasADi function evaluation times do **not** imply equal solver performance. The current path can spend additional time on unnecessary ambient matrices, manifold retraction construction, mixed-graph derivative propagation, defect factorization, and redundant workspaces. These costs are primarily architectural, not inherent to manifold optimization.

**Recommended decision:** Keep the present tangent-first design; do not rewrite the solver. Amend `PLAN.md` to establish `StateSpace` as the sole authority for manifold geometry, make geometry caches node-local and lazy, precompile mixed-graph tangent mappings and dispatch, and specialize Pinocchio defect transport analytically. Defer exact-Hessian curvature optimization because Gauss-Newton dominates expected usage. Introduce a unified, low-noise diagnostic policy for **all expensive compatibility paths**, including numerical state-space derivatives, ambient native/graph bridging, and unexpectedly generic defect transport. Treat forward dynamics as a first-class, high-priority native hot path: fuse ABA value/derivative evaluation and reuse contact KKT factorization within combined calls. Explore sparsity only after measuring the streamlined dense implementation.

## 2. Status against the existing plan

| Plan area | Observed state | Remaining work |
|---|---|---|
| 1. Tangent contracts | Native tangent interfaces and output conventions exist | Clarify base-point/space identity as explicit contracts and separate geometry ownership from solver code |
| 2. Direct native derivatives | Native Pinocchio tangent derivatives and mixed-graph fast paths exist | Improve selection, avoid ambient fallbacks caused by unrelated capability flags, compile dispatch at graph construction |
| 3. CasADi perturbation derivatives | Symbolic retractions, tangent Jacobians, mixed bridging, and exact local curvature are implemented for supported spaces | Keep symbolic geometry associated with state-space policy; profile graph boundaries and fallback paths |
| 4. Structured defect transport | Product-space blocks, Pinocchio joint blocks, dense fallback, and rank checks are implemented | Add analytical Pinocchio transport and matrix-free/in-place application; preserve general fallback |
| 5. Workspace/solver cleanup | Tangent buffers, caching, and some directional kernels exist | Remove unconditional ambient work; centralize and reuse geometry, reduce graph intermediates; fuse repeated forward-dynamics kernels |
| 6. Validation and measurement | Derivative, defect, concurrency, and microbenchmark tests exist | Expand full-solver equivalence, cache invalidation tests, controlled A/B experiments, and slow-path warnings/counters |

## 3. Design principles

1. **`StateSpace` owns all geometric semantics:** `integrate`, `difference`, retraction/projection derivatives, defect transport, state validation, manifold-specific structure and local chart conventions. iLQR requests operations and consumes their results; it should not contain Pinocchio-specific mathematics.
2. **Immutable state-space definitions, mutable node-local workspaces:** static structural metadata belongs to `StateSpace`; state-dependent cached geometry belongs in `StateSpaceWorkspace` associated with node/evaluation context. This avoids shared mutable state across worker threads.
3. **Compute on demand, then cache:** do not construct `Rx`, its projection, or defect transport merely because a manifold state is present. A direct tangent function should incur no ambient-conversion cost.
4. **Prefer native tangent composition:** derivative graphs should compose tangent Jacobians or tangent Jacobian products, using ambient compatibility only when the chart mapping is not established.
5. **Keep the mathematical problem unchanged:** do not eliminate transport on infeasible shooting trajectories; do not weaken quaternion, rank, bounds, or globalization behavior for speed.
6. **Make slow compatibility visible:** emit targeted diagnostics when an expensive numerical or ambient compatibility path is actually used, but never produce a warning storm on normal iterations.

For CasADi symbolic retractions, the implementation can be attached to a state-space-specific symbolic policy/adapter so the geometry contract is centralized without forcing the core `StateSpace` class to depend on CasADi.

## 4. Confirmed or plausible performance bottlenecks

### 4.1 Unconditional retraction and ambient work [high confidence]

[`IntermediateCost::quadratize()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr.cpp#L2000-L2060) initializes `_Q`, `_P`, `_q` in storage coordinates and builds `_Rx` even when all cost entities return tangent-local contributions. [`Constraint::linearize()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr.cpp#L2388-L2430) similarly builds `_Rx` before dispatching native tangent constraints.

**Change:** Separate local and compatibility aggregation. Allocate and initialize ambient buffers only if at least one entity requires them. Request one lazily cached retraction for any compatibility consumers at the node, and use its projection only if needed. Keep storage-coordinate partial-bound semantics intact.

**Expected effect:** Lower fixed overhead per node and avoid large zero-fill and matrix construction for native-only problems.

### 4.2 Mixed graph tangent dispatch [high confidence in overhead, workload-dependent effect]

[`GraphFunction::forwardDirectional()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_symbolic.cpp#L558-L620) recognizes a direct native tangent path through `nativeDirections()`, which walks static input selections at evaluation time. Otherwise it gathers and propagates general directional matrices through `valueAndJacobianProduct()`.

The fast-path condition includes `!op.function->hasJacobianProduct()`. This combines **coordinate compatibility** with **availability of a specialized Jacobian-product kernel**, although a function could support both tangent derivatives and efficient tangent directional products. In such cases, the flag can force use of the general compatibility branch; whether that is actually slower depends on the native implementation.

**Change:** During graph construction, classify each native call as:

- `DirectTangentJacobian`
- `DirectTangentJacobianProduct`
- `AmbientCompatibility`

Store the validated state-space identity, chart convention and native-to-stage tangent index mapping in an immutable dispatch plan. At runtime, only evaluate the selected kernel and scatter/compose the result. Preserve an ambient fallback for transformed, reordered or otherwise nonmatching arguments. Do not decide chart compatibility solely by matching dimensions.

Suggested optional interface:

```cpp
virtual void valueAndTangentJacobianProduct(
    Input input,
    MatrixInput tangent_directions,
    VectorOutput value,
    MatrixOutput product);
```

Default implementations may multiply a tangent Jacobian, while specialized native functions can avoid materializing it. This should not replace existing ambient `Function` compatibility APIs.

**Expected effect:** Predictable dispatch and fewer introspection, projection and intermediate-matrix operations, particularly for larger mixed graphs. The measured simple-graph gain is modest, so prioritize based on workloads.

### 4.3 Missing centralized geometry cache [high-confidence opportunity]

`PinocchioModelWorkspace` already supports node-local cached kinematics and shared `Pinocchio::Data` through `EvaluationContext`. Extend the analogous principle to `StateSpace` geometry rather than duplicating or caching matrices inside separate iLQR cost, constraint and dynamics workspaces.

Proposed conceptual interface:

```cpp
class StateSpace {
public:
    virtual std::unique_ptr<StateSpaceWorkspace> createWorkspace() const;
    virtual void retractionJacobian(
        Input x, MatrixOutput R, StateSpaceWorkspace&) const;
    virtual void defectTransport(
        Input stored, Input predicted,
        MatrixOutput T, VectorOutput defect,
        StateSpaceWorkspace&) const;
};
```

Cache static block/joint layouts at construction and state-dependent data lazily by evaluation context. Account for **distinct simultaneously live base points**: current state, predicted next state, stored next state, and trial state. Avoid a single unqualified last-state cache. Use explicit validation/generations or exact keying and deterministic invalidation. Share work within each node, not mutable workspaces between concurrent nodes.

**Reuse targets:** retraction Jacobian (only if requested), ambient projection (compatibility only), defect geometry within a derivative pass, robot forward kinematics, native graph values/Jacobians when the same input and function are used more than once. Never cache an expensive object merely to populate a cache.

### 4.4 Defect transport [real manifold cost; analytically reducible]

For stored state `q_s`, predicted state `q_p`, and `g = difference(q_s, q_p)`, Horizon currently builds `Dfrom` and `Dto` and solves:

```text
T = -inverse(Dfrom) * Dto
 d = -inverse(Dfrom) * g
```

The code uses numerical solves, not explicit matrix inversion, and exploits independent blocks. This is correct for generic manifolds. For Pinocchio Lie-group configurations, an equivalent analytical specialization on the smooth chart is:

```cpp
pinocchio::difference(model, stored, predicted, gap);
pinocchio::dIntegrate(model, predicted, -gap, T, pinocchio::ARG0);
defect = gap;
```

Equivalently, the transport `T` is the adjoint of the group displacement for the right-increment convention. Apply it directly to dynamics Jacobians using `pinocchio::dIntegrateTransport(model, predicted, -gap, A, pinocchio::ARG0)` and likewise for `B`, avoiding the full transport matrix where possible. The `ARG0` choice and direction of transport are essential.

**Change:** Expose virtual/specializable defect transport in `StateSpace`, implement in `PinocchioConfiguration`, and let `ProductSpace` dispatch across configuration and Euclidean velocity components. Keep the generic block-LU and dense implementations as fallbacks. Verify near branch cuts and against the current rank/exception semantics; do not assume globally smooth logarithm coordinates.

The repository's profiling-disabled microbenchmarks report structured versus dense transport of about 9.6 us versus 27.3 us at tangent dimension 36. Analytical transport could remove still more work, but full-solver benefit remains unmeasured.

### 4.5 Sparsity and derivative assembly [promising, lower priority]

Pinocchio frame Jacobians are sparse in the **structural dependency** sense: a frame depends on ancestors, not unrelated branches. Current native frame functions and graph propagation use dense derivative matrices. Structural masks can reduce selected-column propagation and Gauss-Newton accumulation.

**Change:** Optionally expose static tangent dependency sets per output or frame, derived from Pinocchio joint ancestry (including mimic joints and model-specific couplings). Propagate active sets through the graph. Accumulate `J_active^T J_active` into the appropriate dense stage blocks. Keep the backward pass dense initially.

**Do not** broadly convert all Pinocchio derivatives to `Eigen::SparseMatrix`. ABA forward-dynamics derivatives and inverse mass matrices may be dense despite efficient tree-structured algorithms; small dense Eigen kernels often outperform generic sparse structures. Also preserve cross-terms generated when functions combine different branches.

### 4.6 Unified slow-compatibility diagnostics [implement now; numerical curvature optimization deferred]

The warning recommendation should cover **all potentially expensive compatibility paths**, not only exact-Hessian curvature. The goal is to make unexpected fallback costs easy to identify without changing numerical behavior or flooding logs in a multiple-shooting, multithreaded solve.

**Warning candidates, with the triggering condition and preferred remedy:**

| Category | Actual slow path | Warning condition / remedy |
|---|---|---|
| Generic numerical geometry | `StateSpace::retractionJacobian()` default central finite differences | Warn on actual invocation for a performance-sensitive state space; suggest an analytical override. |
| Generic numerical geometry | `StateSpace::differenceJacobians()` default central finite differences | Warn on actual invocation; suggest analytical `dDifference` or equivalent. |
| Generic numerical geometry | `StateSpace::retractionHessian()` default central finite differences | Warn on actual invocation; this is particularly expensive for large tangent dimensions. Defer optimizing the method until exact Hessians are required. |
| Implicit geometric projection | Generic `tangentProjection()` / `projectDirections()` and native compatibility adapters | Warn when projection is unexpectedly required by an intended direct-tangent path; distinguish projection overhead from an underlying finite-difference retraction so root causes are not double-reported. |
| Native derivative compatibility | `FunctionWorkspace::linearizeLocal()` falls through to ambient `valueAndJacobianProduct()`, or a tangent function is handled via ambient projection | Warn for expected tangent-capable native functions when the direct match failed; identify incompatible space identity, input selection, coordinate ordering, or unsupported product kernel when known. |
| Mixed-graph compatibility | `GraphFunction::forwardDirectional()` selects the general branch instead of direct tangent propagation | Emit a **setup-time** warning for native leaves with a known tangent implementation but unrecognized mapping; include graph/function name and reason. Runtime counters can record how often the path executes. |
| CasADi derivative compilation | `compileLocalDerivatives()` cannot create local derivatives, so execution uses ambient derivatives/adapters | Warn at setup when this changes the chosen execution path, and report why (unsupported symbolic retraction/difference, incompatible input layout or other known restriction). Do not warn simply because compilation does not expand an expression. |
| Generic defect transport | Unexpected use of dense/block factorization when a known analytic Pinocchio transport should be available | Warn at setup or first execution when a specialized path was requested/expected but cannot be used. **Do not warn for routine, intentionally generic small/custom-state-space solves** unless a performance threshold is configured. |
| Unfused common native dynamics | Combined forward-dynamics value/Jacobian invokes redundant ABA or recomputes contact KKT factorization | Report at setup or once during performance diagnostics if a known fused kernel was expected but unavailable; count redundant nominal computations. Do not warn for intentional value-only ABA or ordinary KKT solves. |

`PinocchioConfiguration` currently provides analytical `retractionJacobian()` but not `retractionHessian()`. The inherited Hessian fallback performs four integrations per upper-triangular tangent pair; at `nv=18`, this means 684 integrations for a single invocation. This is the clearest example of a **numerical** fallback worth warning about, but it is not the only costly fallback. Ordinary Gauss–Newton and direct tangent first-order paths do not normally invoke it.

**Diagnostic policy:**

- **Emit only when a slow path is selected or actually invoked.** Distinguish static/setup-time dispatch decisions from dynamic numerical fallbacks; no speculative warning about a fallback that is never exercised.
- **Default to once per distinct `(solver or evaluation context, function/state space, fallback kind)`**, rather than once per node, iteration, or worker thread. Avoid repeated formatting, string lookup and locking in hot loops; worker threads can increment counters and surface diagnostics at a safe reporting point.
- Include an **actionable reason**: native/casadi graph identity, fallback kind, expected derivative mode, base-point/chart incompatibility where identifiable, tangent and storage dimensions, and a suggested direct-tangent/analytical alternative.
- Provide **configurable verbosity** such as `off`, `once` (default), `verbose` and optional `strict` diagnostics for performance testing. `strict` may treat selected unexpected fallbacks as errors **only if explicitly requested**; ordinary behavior remains unchanged.
- Track **counters and optional accumulated time** per fallback kind, including setup-time graph classifications; provide a concise end-of-run summary. Track actual uses rather than falsely implying a path is slow solely from its name.
- **Avoid noise** for deliberate cheap compatibility: Euclidean identity operations, unavoidable user-selected ambient APIs, small intended dense solves, and symbolic expressions that simply were not expanded should not be warned about by default. Allow explicit suppression for known intentional legacy uses.
- **Do not double-count nested fallbacks**: for example, generic projection that itself invokes finite-difference retraction can report one root-cause warning plus separate counters, rather than two indistinguishable warnings.
- Test warnings under single- and multi-threaded execution, line-search retries, cloning, repeated graph use and cache invalidation. Validate that enabling counters/warnings does not measurably slow normal hot paths and does not change numerical outcomes.

A representative setup-time diagnostic could read:

```text
[ilqr/performance] Native graph leaf 'foot_position' uses ambient
Jacobian-product compatibility: tangent input mapping is not recognized.
This may build/project intermediate derivatives. Check the declared
StateSpace identity and graph argument selection.
```

A representative numerical fallback warning could read:

```text
[statespace/performance] Finite-difference retractionHessian invoked
for PinocchioConfiguration (nq=19, nv=18; 684 integrations/call).
Exact-Hessian compatibility is expensive; use Gauss-Newton or provide
an analytical curvature contraction. This warning is emitted once.
```

**Decision:** Implement the general diagnostic framework now. Keep analytical retraction-Hessian implementation **deferred** until profiling shows meaningful exact-Hessian usage. Warning emission must not become a performance bottleneck itself.

### 4.7 Native workspaces and graph reuse [workload-dependent]

Native operation costs also include copying `[x;u;p]` inputs, virtual dispatch, gathering graph intermediates, buffers and cloned workspaces. `PinocchioModelWorkspace` already shares kinematic preparation within a node; this depends on passing compatible workspace prototypes. The graph's cache should share the **same native result** for identical function/inputs across graphs or cost/constraint entities when their evaluation context permits, without violating isolation or invalidation rules. Avoid cloning or recomputing identical robot data across sibling functions.

### 4.8 Native forward dynamics: high-priority hot-path review [confirmed duplicated work]

**Priority:** P0 performance in the native path, ahead of structural sparsity and analytical defect specialization for workflows dominated by dynamics evaluation. This audit examines both unconstrained articulated-body forward dynamics (`RobotQuantity::ForwardDynamics`) and contact-constrained dynamics (`PinocchioContactDynamics`). Source review only; quantitative speedup is not yet measured.

#### 4.8.1 ABA forward dynamics: avoid `aba()` plus `computeABADerivatives()` in one linearization

Current implementation:

- [`PinocchioRobotFunction::Impl::evaluateDynamics()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_robot_dynamics.cpp#L13-L37) evaluates `RobotQuantity::ForwardDynamics` through `pinocchio::aba(model, data(), q, v, tau)`.
- [`PinocchioRobotFunction::Impl::jacobianDynamics()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_robot_dynamics.cpp#L108-L129) calls `pinocchio::computeABADerivatives(model, data(), q, v, tau)`, then copies `data().ddq_dq`, `data().ddq_dv`, and `data().Minv` into the Jacobian.
- [`TangentFunction::valueAndTangentJacobian()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_state_space.cpp#L407-L417) defaults to calling `evaluateImpl()` and then `tangentJacobian()`; [`PinocchioRobotFunction`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/include/horizon/pinocchio_robot.h) does not override this combined method.

Therefore, **a combined value-plus-tangent-Jacobian call currently performs both an ABA value computation and a from-scratch ABA derivative computation**. This is a source-confirmed redundancy, not a demonstrated timing regression.

Pinocchio's current implementation of `computeABADerivatives(model, data, q, v, tau)` calculates accelerations in `data.ddq` while computing derivatives; see [Pinocchio's ABA derivative implementation](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/aba-derivatives.hxx). A specialization can use that result rather than running a separate `aba()` call:

```cpp
// Illustrative specialization of the combined tangent evaluation:
if (_impl->quantity == RobotQuantity::ForwardDynamics)
{
    _impl->prepare(z);                // Normalize q once.
    _impl->workspace->invalidate();  // Until precise cache validity exists.
    const auto v = z.segment(model.nq, model.nv);
    const auto tau = z.tail(model.nv);
    pinocchio::computeABADerivatives(model, data(), _impl->q, v, tau);
    value = data().ddq;
    jac.leftCols(model.nv) = data().ddq_dq;
    jac.middleCols(model.nv, model.nv) = data().ddq_dv;
    // Copy data().Minv and ensure both triangles are valid per API/version.
    jac.rightCols(model.nv) = data().Minv;
    return;
}
// Generic behavior remains for other quantities.
```

This is **illustrative**, not a ready-to-compile patch: it should be implemented via the class's `valueAndTangentJacobian()` override with the appropriate field access, argument validation and symmetry handling. Keep the existing `aba()`-only `evaluateImpl()` for line search and other value-only calls: **do not compute derivatives during every forward rollout**.

Additional modest improvement: `jacobianDynamics()` currently allocates and copies an entire `nv x nv` temporary (`ilqr::Matrix inverse = data().Minv`) solely to symmetrize it. For a first-order hot path, copy the upper triangle into the output Jacobian block and mirror the lower triangle **in place**, using a method compatible with supported Pinocchio versions. The current Pinocchio documentation does not universally promise that `data.Minv`'s lower triangle is filled; correctness must not rely on its incidental contents.

#### 4.8.2 Contact forward dynamics: reuse the nominal KKT solve and factorization

[`PinocchioContactDynamics::Impl::solve()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_contact.cpp#L110-L160) computes contact kinematics, mass matrix (`crba`), nonlinear effects, builds a `(nv+nc) x (nv+nc)` KKT system, applies `FullPivLU`, and solves for `[vdot; contact forces]`.

The inherited combined method currently invokes:

1. `evaluateImpl()`: `solve()` and factor KKT.
2. `tangentJacobian()`: **`solve()` again**, recomputing its kinematics, mass matrix, nonlinear effects, KKT factorization and nominal solution before solving the linearized KKT equations with `factor.solve(rhs)`.

This is a more significant potential cost than small matrix copies. Override the combined method and share **one** per-evaluation `solve()` result and its factorization between value and derivative construction. Split the implementation into logically distinct `prepareNominalKKT()` and `linearizeFromNominalKKT()` operations. Reuse per-node allocated matrices and vectors. Keep the cheap value-only route and do not reuse a factorization when any of `q`, `v`, torques, contacts or parameters affecting the KKT problem have changed.

Do not casually replace `FullPivLU` with a faster factorization: its rank checks, threshold and residual checks are part of the present failure semantics. After fusion, a separate benchmark may compare robust factorization alternatives on well-conditioned and nearly singular contact configurations.

#### 4.8.3 Workspace invalidation and repeated Pinocchio preparation

[`PinocchioRobotFunction::evaluateImpl()` / `tangentJacobian()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_robot.cpp) call `prepare()` and then unconditionally `workspace->invalidate()` for dynamics quantities. `PinocchioContactDynamics` does likewise in both operations. This is conservative and protects against algorithms that mutate `Pinocchio::Data`, but it can defeat sharing of kinematic results among native leaves at the same node.

**Change:** First fuse value/Jacobian calls to remove repeated normalization and invalidation. Then design **precise operation-specific validity tracking** in the node-local Pinocchio workspace, distinguishing cached kinematics, joint Jacobians, acceleration/ABA results, and KKT factorization. Only mark data reusable after establishing which Pinocchio algorithms produce it and which overwrite it. Never treat a shared `Pinocchio::Data` object as proof that every cached field is valid. Keep this backend cache separate from `StateSpace` geometry caches while sharing evaluation contexts where safe.

#### 4.8.4 Graph and control mapping

`RobotQuantity::ForwardDynamics` already derives from `TangentFunction` and exposes Jacobians directly in `q` tangent coordinates and Euclidean `v/tau` coordinates; it should remain on the native tangent graph dispatch path. Avoid ambient Jacobian/projection compatibility when registered with canonical `[q; v; tau]` arguments. If `tau = S u` for a floating-base robot, keep actuation-selection mapping static and compose the control block as `B = Minv * S` without rebuilding arbitrary dense graph inputs where a direct mapping is provable. This is a secondary, benchmark-dependent refinement, not a replacement for computing general ABA derivatives.

#### 4.8.5 Tests and benchmarks required before adoption

Existing [`testNativeRobot.cpp`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/tests/testNativeRobot.cpp) checks standalone ABA values against Pinocchio and compares first derivatives to manifold finite differences; it also tests constrained dynamics derivatives. Add coverage focused on **combined-call fusion**, including:

- Compare `valueAndTangentLinearization()` against separate `evaluate()` and `jacobian()`-equivalent tangent evaluations for arbitrary nonzero `q/v/tau` and free-flyer orientations.
- Verify **one** ABA derivative call and **zero redundant `aba()` calls** per combined unconstrained evaluation, using instrumentation or a testable backend wrapper; retain `aba()`-only behavior for value-only calls.
- For contact dynamics, verify **one** KKT construction/factorization per combined value/Jacobian call, while the derivative uses the existing factorization; verify identical `[vdot; forces]`, derivatives and failure behavior.
- Exercise repeated identical inputs, changed inputs, multiple graph leaves sharing a node context, multithreaded nodes, line-search trials, exceptions and cache invalidation.
- Include small and large `nv`, fixed-base and free-flyer models, actuation selection, zero/nonzero contact sets, nonsingular and near-singular contact configurations.
- Time separately: **ABA value only**, **ABA derivatives only**, **current combined path**, **fused combined path**, **contact KKT value only**, **contact KKT combined**, **full graph/sweep**, and **full solver**. Include allocations and cache validity statistics. Never infer a solver-level gain from isolated kernel measurements alone.

**Diagnostic integration:** An unexpectedly unfused native `ForwardDynamics` value/Jacobian path or a generic ambient derivative bridge should be identifiable by the unified diagnostics. A normal dense ABA derivative or intentional robust KKT factorization is **not** a compatibility warning merely because it is computationally expensive.

**Decision:** Add ABA and contact-KKT fusion as **early priority performance work**, without changing the state-space ownership principle, native derivative conventions, contact mathematics, or globalization semantics.

## 5. Evaluation strategy

A fair performance comparison needs phase-level measurements, not equal `evaluate()` costs alone:

`T_iteration = T_values + T_derivatives + T_graph + T_geometry + T_assembly + T_backward + T_line_search`. For forward dynamics, additionally isolate nominal ABA, derivative ABA, KKT factorization, and KKT derivative solves.

Run these controlled comparisons:

1. Same manifold problem, direct native tangent derivatives versus native ambient compatibility.
2. Same manifold problem, direct Pinocchio native calls versus mixed Pinocchio/CasADi graphs.
3. Same manifold problem, structured defect solve versus analytical Pinocchio transport.
4. Same manifold problem, current unconditional `Rx`/ambient allocation versus lazy workspace implementation.
5. Fused versus unfused ABA value+Jacobian and contact KKT value+Jacobian, with value-only benchmarks to detect rollout regressions.
6. Native frame residuals with and without tangent dependency masks.
6. Optional Euclidean CasADi versus manifold CasADi comparison as a **formulation comparison**, not a strict like-for-like performance ablation when state representations/problems differ.

Measure separately: values, local Jacobians, graph propagation, cost/constraint assembly, state-space cache hits/misses, **slow-compatibility fallback counts and optional time**, defect transport, backward pass, derivative sweep, complete solve, allocations and peak node-local workspace memory. Use identical inputs, controls, initial guesses, problem sizes, thread counts and compiler/build settings; separate setup/codegen time from run time. Repeat profiling-disabled wall-clock trials and instrumented phase/counter trials. Record iteration counts, line-search acceptances and feasibility, not just runtime.

Repository-reported, profiling-disabled reference numbers (not independently reproduced):

| Comparison | Direct / structured | Compatibility / dense |
|---|---:|---:|
| Native graph propagation | 1.06-1.07 us | 1.26-1.27 us |
| Dynamics derivative kernel | 1.99-2.04 us | 5.71-5.74 us |
| CasADi local derivatives | 0.38-0.39 us | 1.80-1.82 us |
| Complete 16-node derivative sweep, serial | 77.2-78.9 us | 220.4-224.8 us |
| Defect transport, tangent dimension 36 | 9.55-9.77 us | 27.18-27.38 us |

These results support the tangent-first design but do **not** establish an end-to-end speedup for arbitrary humanoid workloads.

## 6. Correctness and robustness requirements

- Preserve tangent-space/base-point contracts; compare against finite differences on the manifold and existing ambient implementation.
- Validate analytical defect transport for nonzero gaps, coupled free flyers, velocity products, quaternion sign changes, near-pi rotations, zero gaps, and mixed-scale numerical cases. Retain generic fallback and appropriate diagnostics.
- Test native dispatch with direct selections, product-space components, transformed/reordered/sliced inputs, parameters, and custom Jacobian-product kernels. The optimized path must match the compatibility path.
- Test geometry cache invalidation on state changes, predicted/stored state distinctions, line-search trials, exceptions, evaluation-context changes, cloned solvers and multithreaded nodes.
- Verify partial storage-coordinate state bounds, full-state equalities and globalization semantics remain unchanged.
- Compare complete solver steps, multipliers, residuals, accepted/rejected trials, objectives and trajectories, not just local Jacobians.
- Test structural sparsity for multi-frame expressions and off-branch zero columns; verify Hessian/normal-equation cross-block terms are preserved.
- Test fused ABA and contact-KKT value+derivative paths against existing independent ABA, finite differences and full solver behavior; assert nominal algorithm/factorization counts and cache invalidation, including failures and concurrency.
- Test fallback warnings for generic finite-difference geometry, unexpected ambient bridges, graph dispatch, CasADi local compilation failure, and analytic-transport mismatch; ensure diagnostics are deduplicated, thread-safe, actionable and numerically inert.

**Separate pre-existing correctness backlog from the tangent performance work:**

- [`setIndices()` / `updateIndices()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr.cpp#L634-L731) updates entity node indices without synchronizing the batched-cost node-to-batch map and registered batch range created by [`setBatchedCost()`](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_managed.cpp#L14-L104). Changing indices after registration can direct a cost to a stale batch slot. Fix and regression-test before merge.
- Terminal costs are documented as state-only, but the API permits terminal-control dependence while the backward pass initializes only the terminal state quadratic. Either reject terminal-control-dependent functions or change the problem model explicitly. This is separate from the tangent optimization.

## 7. Proposed amendments and implementation order

**Phase A - correctness and baseline (merge gate).** Fix batched-cost index synchronization; enforce/document terminal semantics; establish automated benchmarks and full-solver comparison baselines.

**Phase B - state-space ownership, diagnostics and lazy caching (highest priority).** Add a unified, configurable warning/counter mechanism for expensive compatibility paths; introduce `StateSpaceWorkspace` and explicit cache lifetime; move manifold-specific transport, retraction and validation behavior behind the state-space API; make `Rx`, projections and ambient matrices lazy; preserve `PinocchioModelWorkspace` reuse.

**Phase B2 - forward-dynamics kernel fusion (highest priority, parallel with Phase B).** Override native combined value+tangent Jacobian evaluation for ABA; reuse `data.ddq` from `computeABADerivatives` and avoid an extra ABA value call. Fuse contact-constrained dynamics around a single KKT factorization per combined evaluation. Keep value-only paths lean; verify results, cache invalidation, solver parity and profiling-disabled wall time.

**Phase C - compile mixed-graph derivative plans (highest priority).** Precompute coordinate mappings at graph construction, distinguish tangent Jacobian from tangent Jacobian products, keep conservative ambient compatibility, and benchmark graph dispatch and allocations.

**Phase D - analytical Pinocchio defect specialization (high priority).** Implement `difference` + `dIntegrate(ARG0)`; optionally apply `dIntegrateTransport` directly to `A`/`B`. Verify parity for infeasible multiple shooting and numerical edge cases.

**Phase E - structural sparsity (experimental).** Add optional frame dependency metadata and restricted Gauss-Newton assembly only if representative profiling justifies complexity.

**Phase F - exact Hessians (deferred).** Use the Phase B slow-path diagnostics to identify actual finite-difference curvature usage; implement analytical curvature later only when needed.

### Acceptance criteria

A change is complete when it (1) preserves derivatives and full-solver behavior within documented numerical tolerances, (2) does not worsen thread safety or cache correctness, (3) demonstrably removes its targeted work on direct tangent paths, and (4) reports unexpected slow compatibility paths without flooding logs or changing numerical behavior, and (5) has stable same-problem profiling-disabled measurements with documented setup/run separation and any measured trade-offs.

## 8. Bottom line

**Do not replace the tangent-first architecture. Finish isolating geometry and compiling the native derivative bridge.** The biggest near-term opportunities are **fusing the frequently used native ABA and contact forward-dynamics value/derivative paths**, avoiding ambient work for tangent-native functions, ensuring native Jacobian products remain tangent-native, sharing state-space geometry safely, and eliminating generic Pinocchio defect factorizations. Sparsity remains optional; exact curvature optimization is deliberately postponed. All expensive compatibility paths should be observable through low-overhead, deduplicated warnings and counters.

## 9. Principal source references

- [Implementation plan](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/PLAN.md)
- [`StateSpace` interface](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/include/ilqr/state_space.h)
- [State-space geometry and generic defect transport](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_state_space.cpp)
- [Pinocchio configuration, integration, native frame functions](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_kinematics.cpp)
- [iLQR derivative and assembly paths](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr.cpp)
- [Managed workspace and derivative dispatch](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_managed.cpp)
- [Mixed symbolic/native graph](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_symbolic.cpp)
- [CasADi tangent derivative compilation](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/ilqr_casadi_function.cpp)
- [Repository benchmarks and experimental protocols](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/README.md)
- [Pinocchio analytical joint configuration derivatives](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/joint-configuration.hxx)

- [Native Pinocchio robot wrapper and normalization](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_robot.cpp)
- [Native forward/inverse dynamics and ABA derivatives](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_robot_dynamics.cpp)
- [Native contact KKT dynamics](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/src/pinocchio_contact.cpp)
- [Native robot derivative regression tests](https://github.com/ADVRHumanoids/horizon/blob/ilqr_function_manager/horizon/cpp/tests/testNativeRobot.cpp)
- [Pinocchio ABA analytical derivative source](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/aba-derivatives.hxx)