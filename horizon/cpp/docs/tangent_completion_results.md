# Tangent-space iLQR completion: implementation and acceptance

The implementation continues `2f83f01`, with the architecture review in baseline
commit `4392920a27290d9c4cadfccf40adb1cdfacd84f5`. It preserves trajectory storage,
infeasible multiple shooting, terminal last-control evaluation, exact-Hessian
curvature, Gauss–Newton assembly, and legacy line-search semantics.

## Delivered behavior

- Batched cost registrations, selected-state buffers, node-to-batch mappings,
  and full-horizon flags are synchronized before cloning entities. Empty updated
  selections do not prepare or read invalid batch slots.
- Node evaluation contexts own geometry workspaces with exact-input and
  generation invalidation and separate state roles. Lazy derivative dispatch
  avoids compatibility retractions/projections and ambient cost/constraint
  aggregation on fully direct paths. Disabled bound penalties do no geometry
  work. Partial storage bounds share requested retractions; full-state manifold
  equalities retain their difference-based semantics.
- Compatibility diagnostics provide off/once/verbose modes, registered node-local
  counters, solver-thread reporting, and a programmatic summary. Numerical
  fallbacks and unsupported compilation retain their existing mathematical paths.
- Native ABA and contact combined calls are fused; value-only routes and KKT
  thresholds/residual checks remain unchanged. Explicit algorithm counters make
  the removed work testable.
- Graph plans classify tangent Jacobian, tangent product, and ambient paths and
  precompute chart mappings for first-order and exact-quadratic evaluation.
  Context changes invalidate cached implementation pointers as well as the plan.
  Symbolic geometry lives in type-associated CasADi adapters outside the numerical
  core.
- Pinocchio transport uses the analytical integration derivative and specialized
  application, retaining the existing rank certification and generic fallback.
  Non-normalized storage and a conservative branch-cut region use the original
  derivative solve.

## Correctness evidence

The Release build uses GCC 13.3, `-O3 -DNDEBUG`, native Pinocchio, and
`HORIZON_PROFILING=OFF`. Fifteen relevant CTest suites and 24 managed legacy cases
pass, including new regression checks for reindexing, terminal derivatives,
geometry roles/generations/exceptions, context replacement, arbitrary tangent
seeds, both product capabilities, symbolic adapters, exact Hessians, zero
compatibility geometry on direct sweeps, single ABA derivative work, single
contact factorization, quaternion signs, and nonzero/near-branch-cut transport.

The deterministic `recordLegacySolver` fixture records trajectories, dynamics
Jacobians/defects, backward steps and multipliers, accepted trials, objectives,
and residuals for serial/two-thread and Riccati/KKT configurations. Baseline and
updated traces have the same layout and agree to near machine precision. Raw
trace data and separate allocation snapshots are retained with the results.

The pre-existing `filter_sqp` failure is isolated as
`ManagedIlqr.QuaternionShootingWithAlternativeGlobalization`; it still reports
`restoration_failed`, stationarity `0.00011107647118718811`, with KKT disabled.
It is outside the legacy acceptance gates. The original legacy quaternion
shooting coverage remains enabled in its own test.

## Measurement method

`tools/benchmark_tangent_completion.py` alternates baseline/updated build order
for three rounds, five measured samples per configuration, and one excluded
warmup per run. Spot uses 16/32 nodes and both acceleration/force and torque
formulations. Kyon uses 30 nodes, collision on/off, and serial/two-thread execution.
Formulations, initial guesses, compiler settings, and legacy globalization are
identical. Setup time, raw wall samples, iteration counts, feasibility, final
trajectories, Kyon accepted-trial CSVs, and existing derivative-kernel/sweep
measurements are retained. No builds or instrumented runs overlap wall sampling.

The baseline library/headers/executables were preserved before edits. Both Kyon
harnesses use the same optional collision-timing switch, disabled for wall time;
the old always-timed harness is not used as a wall-time baseline. The standalone
native-kernel harness is likewise compiled identically against both libraries.

Allocation measurements use `tools/tangent_allocations.c` in separate
`LD_PRELOAD` runs. They report process-wide malloc-family calls, requested bytes,
and live/peak bytes, including setup, native libraries, retained solver
workspaces, and allocator padding. They are not solver-exclusive workspace
sizes and must not be interpreted as wall-time measurements.

## Results on the test machine

12th Gen Intel Core i7-12700, 20 hardware threads; timings are machine dependent.

| Native kernel | Baseline µs | Updated µs | Change |
|---|---:|---:|---:|
| aba_value | 2.464 | 2.452 | -0.5% |
| aba_combined | 14.294 | 12.067 | -15.6% |
| contact_value | 8.695 | 8.641 | -0.6% |
| contact_combined | 38.453 | 29.068 | -24.4% |

Native medians use 14 samples per kernel, 2,000 calls per sample, excluding
100 warmup calls. Combined ABA/contact work is removed by explicit algorithm-count
assertions; value-only measurements remain within run variability.

| Complete workload | Baseline ms | Updated ms | Change | Baseline σ / median |
|---|---:|---:|---:|---:|
| kyon_C0_T0 | 26.997 | 25.172 | -6.8% | 3.4% |
| kyon_C0_T2 | 19.884 | 19.711 | -0.9% | 5.9% |
| kyon_C1_T0 | 3162.852 | 3163.000 | +0.0% | 0.3% |
| kyon_C1_T2 | 1779.011 | 1794.992 | +0.9% | 0.5% |
| spot_acceleration_force_N16_T0 | 30.836 | 30.032 | -2.6% | 2.0% |
| spot_acceleration_force_N16_T2 | 22.319 | 22.076 | -1.1% | 6.6% |
| spot_acceleration_force_N32_T0 | 61.215 | 61.060 | -0.3% | 1.8% |
| spot_acceleration_force_N32_T2 | 43.378 | 42.877 | -1.2% | 5.0% |
| spot_torque_N16_T0 | 24.511 | 25.374 | +3.5% | 4.1% |
| spot_torque_N16_T2 | 15.655 | 15.683 | +0.2% | 4.1% |
| spot_torque_N32_T0 | 41.462 | 39.609 | -4.5% | 2.6% |
| spot_torque_N32_T2 | 25.648 | 26.001 | +1.4% | 3.3% |

Each complete-workload median uses 15 wall-time samples. There is no consistent
slowdown across paired repeats: each case with a higher pooled median has a paired
round-ratio 95% interval including one. These intervals use three independent round
medians (Student-t on log ratios, two degrees of freedom), rather than treating
correlated solves as independent replicates. Their width supports no detected
regression, not guaranteed performance parity or a uniform solver-level speedup. Spot quality metrics and exported trajectories
match exactly at report precision. Kyon objectives and iteration counts match; the
largest scaled numerical difference across trajectories and non-timing iteration
fields is below `7.2e-9`. The independent complete solver trace contains 43,272
numeric entries and differs by at most `7.0e-15` in absolute value.

The separate four-configuration solver fixture requested 8,872,579 →
8,819,051 bytes through 47,337 → 47,900 allocation calls.
Peak tracked allocated process heap changed from 1,590,720 to
1,607,280 bytes (+16,560 bytes).
This modest retained-memory cost accompanies geometry/dispatch/diagnostic metadata;
these are allocated heap measurements, not resident-set or solver-exclusive sizes.
Complete Spot and Kyon allocation totals and retained-fixture snapshots are in the
[allocation summary](tangent_completion_results/allocations_summary.json).

The Python native/legacy interop suite also passes, including the Python
`getCompatibilitySummary()` API. The end-to-end Kyon comparison/replay test passes
with independent Pinocchio kinematics and explicitly opts into collision counters.

## Reproduction and retained evidence

```bash
cmake -S horizon/cpp -B /tmp/horizon-release \
  -DCMAKE_BUILD_TYPE=Release -DHORIZON_PROFILING=OFF \
  -DHORIZON_WITH_PINOCCHIO=ON -DHORIZON_TEST_SPOT=ON \
  -DHORIZON_TEST_KYON_COLLISION=ON -DBUILD_TESTING=ON
cmake --build /tmp/horizon-release -j2
python3 tools/benchmark_tangent_completion.py \
  --baseline /path/to/preserved/baseline/executables \
  --updated /tmp/horizon-release/tests --output /tmp/tangent-results
/tmp/horizon-release/tests/profileNativeDynamics horizon/examples/urdf/spot.urdf
cc -shared -fPIC -O2 tools/tangent_allocations.c -o /tmp/tangent_allocations.so
LD_PRELOAD=/tmp/tangent_allocations.so \
  /tmp/horizon-release/tests/recordLegacySolver /tmp/legacy.trace
```

Build dependency prefixes must match the local Pinocchio/CasADi installation.
Preserve a matching Release baseline library before applying changes, and compile
the common harness sources against its headers/library. Instrumented Kyon runs
use `HORIZON_BENCH_INSTRUMENT=1`; wall-time runs leave it unset.

- [Wall-time sample summary](tangent_completion_results/summary.json)
- [Native kernel summary](tangent_completion_results/native_summary.json)
- [Validation record](tangent_completion_results/validation.json)
- [Raw reports, trajectories, traces, logs and allocation captures](tangent_completion_results/raw_samples.tar.gz)

Structural sparsity, analytical exact-Hessian curvature, alternative factorizations,
broader backend cross-call reuse, and removing rank-certification factorizations
remain deferred as approved.
