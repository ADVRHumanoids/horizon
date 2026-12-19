# Native API walkthrough

Each numbered Python example has a C++ counterpart in `horizon/cpp/examples`.
Run them in order:

1. `01_symbolic`: a CasADi differential-drive model and a terminal objective.
2. `02_parameters`: supply the target as a parameter rather than baking it into the expression.
3. `03_robot_kinematics`: load a URDF and use native frame kinematics and configuration integration.
4. `04_self_collision`: introduce a soft sphere-pair self-clearance cost on the simple arm.
5. `05_environment_primitive`: steer the tool around a sphere on its direct route.
6. `06_environment_mesh`: replace that sphere with a mesh-derived OpenVDB field at the same mid-route location.
7. `07_whole_body_ik`: hold four feet fixed while moving a floating-base robot's tool.
8. `08_whole_body_self_collision`: add the bundled robot's full sphere model and self-collision exclusions.
9. `09_contact_forward`: solve a small arm motion with joint torques as controls and constrained forward dynamics.
10. `10_contact_inverse`: use generalized acceleration and contact forces as controls, with the first six inverse-dynamics rows and contact accelerations constrained to zero.
11. `11_accelerated_collision`: revisit lesson 8 with the Kokkos batched collision cost.
12. `12_realtime_iteration`: turn lesson 11 into real-time iteration MPC; the tool target is a per-node parameter set each tick from a circle or, with `--interactive`, a Viser gizmo.
13. `13_realtime_dynamics`: the same controller on whole-body dynamics: acceleration and foot forces as inputs, underactuation and position-level foot constraints, unilateral normal forces with a load-margin cost, and a posture reference projected each tick into the null space of feet and tool.

`spot_motions` is a native iLQR port of the Spot jump, wheelie, leap, wall-jump,
and twist examples. It defaults to the bundled Spot URDF and accepts `--action`,
the common solver options, and `--visualize` for browser playback in Viser:

```sh
python -m horizon.examples.native.spot_motions --action leap --visualize
```

`spot_contact_motions` plans the same actions with joint torques as controls:
contact forces come out of rigid-contact forward dynamics, switched per node
by a contact-schedule parameter, with Baumgarte velocity stabilization and an
at-rest touchdown constraint. `--backend native` uses the native Pinocchio
graph on the configuration manifold; `--backend symbolic` builds the same
contact dynamics from casadi_kin_dyn on a Euclidean state:

```sh
python -m horizon.examples.native.spot_contact_motions --action jump_forward
python -m horizon.examples.native.spot_contact_motions --action leap --backend symbolic
```

The same action interface is available through the Spot command and the action
dispatcher:

```sh
python -m horizon.examples.native.spot --action jump_forward --visualize
python -m horizon.examples.native.spot_actions --action wheelie --visualize
```

Lessons 05 and 06 place an obstacle on the direct tool route, with the start and target clear. They sample clearance within each interval as well as at the knots. Clearance penalties are soft; sampled checks do not prove continuous collision freedom. Lesson 04 uses an exaggerated self-clearance margin on the simple arm; a multi-link self-collision example would make this lesson more realistic.

Run Python lessons from the repository root, for example `python -m horizon.examples.native.03_robot_kinematics`. For C++, configure `horizon/cpp` with `HORIZON_BUILD_EXAMPLES=ON`; lessons 3 through 11 also require `HORIZON_WITH_PINOCCHIO=ON`. Build the corresponding `native_...` target. With `BUILD_TESTING=ON`, CTest runs each built lesson; Python lessons additionally require `HORIZON_BUILD_PYTHON=ON`.

For example, with the dependencies on `CMAKE_PREFIX_PATH`:

```sh
cmake -S horizon/cpp -B build -DHORIZON_WITH_PINOCCHIO=ON -DHORIZON_BUILD_PYTHON=ON
cmake --build build --target native_03_robot_kinematics pyilqr
ctest --test-dir build -R 'native_03_robot_kinematics' --output-on-failure
```

Enable `HORIZON_WITH_OPENVDB` and/or `HORIZON_WITH_KOKKOS` to build the corresponding optional lessons. Building the default target also builds the mesh converter needed by its CTest fixture.

All lessons accept the same optional arguments: `--nodes` (`-N`), `--threads`,
`--max-iterations`, `--dt`, and `--quiet`. The default time step for the
whole-body IK lessons is `2 / nodes`; the other lessons use a fixed step.
`--urdf`, `--policy`, and `--sdf` override the bundled assets where applicable.
For example:

```sh
python -m horizon.examples.native.03_robot_kinematics --nodes 40 --threads 2
build/native_03_robot_kinematics --nodes 40 --threads 2
```

The mesh lesson requires `HORIZON_WITH_OPENVDB=ON`. It defaults to the bundled
`obstacle.vdb`, generated from the adjacent closed STL using voxel size 0.025
and a 16-voxel band. To regenerate a field or supply your own:

```sh
build/horizon_mesh_to_sdf horizon/cpp/examples/data/obstacle.stl /tmp/obstacle.vdb 0.025 16
python -m horizon.examples.native.06_environment_mesh --sdf /tmp/obstacle.vdb
```

CTest also generates its own mesh fixture. The full-body example uses the
repository's Kyon fixture and collision policy; sphere geometry and sampled
exclusion policies are approximations. The collision costs are soft and
clearance checks are at knots, not between them.

The contact lessons use fixed bilateral point contacts, initialized in static equilibrium. They check dynamics and foot drift at shooting nodes; they do not impose unilateral force or friction limits.

Lesson 11 requires `HORIZON_WITH_KOKKOS=ON` and runs on the execution backend selected by the Kokkos build (CPU or CUDA). Kokkos must remain initialized until every solver and collision cost is destroyed.

Python lesson 11 moves the tool by `(0.4, 0, -0.5)` m. It starts with
`ilqr.hxx_reg=10` and `ilqr.hxx_reg_growth_factor=10` to damp the large initial
steps; the solver reduces this damping as steps are accepted. The much smaller
control regularization alone can send this motion into a colliding local
minimum. The example requires solver convergence within the iteration limit,
as well as successful tracking, fixed feet, and positive knot clearance.


## Terms, weights and time

The lessons state every term with an explicit weight and time convention
(`horizon/terms.py`):

```python
problem.residual("effort", v, weight=.035)                     # sum_k dt_k 1/2 w^2 |v_k|^2
problem.residual("target", tool - goal, weight=10, at="final") # 1/2 w^2 |r|^2 at the last node
problem.constraint("feet", feet, nodes=range(1, n+1), target=feet0)
problem.inequality("clearance", d, lower=.03, enforce="penalty", weight=140)
problem.enforce_bounds("penalty", weight=1e3)                  # or "hard", "auglag"
```

- **Running terms are time integrals** (`over=`, by default every interval):
  refining the grid or changing dt leaves the problem the same. **Point
  terms** (`at="final"`, `"initial"`, a node or a list) are not scaled by
  dt. A term tracked on the final node too, as in lessons 12 and 13, adds
  an `at="final"` twin with weight `w*sqrt(dt)`: the final node counts as one
  more interval.
- **Inequalities say how they are enforced**: `"hard"` (rows of the HPIPM
  step, `ilqr.step_solver = "hpipm"`; IPOPT natively), `"soft"` (elastic
  HPIPM rows) or `"penalty"` (a residual on the violation, any backend).
  State and input bounds take `problem.enforce_bounds(...)`. A choice the
  solver cannot honour raises when the solver is made, naming the options
  that would.
- **Device (Kokkos) costs and rows** are declared on the problem too:
  `problem.device_cost(name, cost, robot=, q=, weight=, over= | at=)` and
  `problem.device_inequality(...)`. iLQR evaluates them natively; IPOPT
  receives device costs through a CasADi callback (`horizon/device_terms.py`).
- `robot.frame("tool")` gives `.position(q)`, `.pose(q)`, `.pose_error(q, target)`,
  `.orientation_error(q, quaternion)`, `.velocity(q, v)` and `.jacobian(q)`.
- `horizon.templates.kinematic(...)` and `contact_dynamics(...)` create the
  variables, dynamics and initial state only (lesson 09 uses the latter);
  `friction_pyramid(forces, mu)` gives linearized friction cones.
- `Solver.make_solver(..., preset="offline" | "hpipm" | "realtime")` applies
  numerical settings (tolerances, Gauss-Newton, per-node merit weights,
  adaptive regularization) under the options you pass; `summary()` lists them.

The old `createResidual`/`createCost`/`createConstraint` keep their meaning
(each residual adds `|r|^2` per node). Weights matter only relative to each
other for the optimum, but iLQR's thresholds and regularization are absolute:
scaling every weight can change the iterations, and on problems with several
local minima the result (lesson 11 changes motion between effort weights
0.029 and 0.03).

## Solutions, summaries and viewers in your own scripts

`solver.solve()` returns a `Solution`: it is truthy when the solver converged
(so `if solver.solve():` keeps working) and carries `status` (`converged`,
`iteration_limit`, `regularization_limit`, `indefinite_hessian`,
`qp_failed`), `iterations`, `time`, `cost`, the violations, `dt`, the
iteration `history` and each variable's trajectory (`solution["q"]`).
`print(solution)` gives a one-line report.

`print(solver.summary())` lists every variable with its bounds, the dynamics,
each term with its node set and cost convention, and the iLQR options that
act as modelling decisions (Hessian approximation, how bounds are enforced,
step solver, merit weights). It shows, for example, when inequality bounds
are set but nothing enforces them; the solver also warns once in that case.

iLQR option names are checked: a misspelled `ilqr.*` key raises a
`ValueError` naming the closest option. `horizon.solvers.ilqr.option_help("reg")`
prints the matching options with their types, defaults and meaning.
`"ilqr.print_level": 0` silences the solver (1, the default, prints one line
per iteration and status messages; 2 adds diagnostics).

`horizon.viz` shows robots in Viser with a few lines:

```python
from horizon import viz

solution = solver.solve()
viz.replay(robot, solution, markers={"target": target}, paths=["tool"])

view = viz.live(robot, q0)                 # in a control loop
view.update(q, markers={"target": p}, paths={"prediction": points}, text="...")

scene = viz.watch(solver, robot, paths=["tool"])   # draw every iterate
solver.solve()
```

`viz.RobotScene` is the building block the three use (robot, ground,
markers, paths, meshes, collision spheres, a gizmo, a status line); pass
`server=` to add the robot to an existing Viser server. GPU lessons scope the
Kokkos runtime with `with pyilqr.KokkosRuntime(): ...`.

To view a Python solution, add `--visualize`. Lessons 1–2 show a matplotlib
trajectory plot; robot lessons start a Viser server at `http://127.0.0.1:8080`.
Install `viser`, `yourdfpy`, and `trimesh` for robot playback (the numerical
examples do not require them when visualization is disabled). Use
`--viewer-port` to change the port (or use 0 to select a free port), and stop Viser with Ctrl-C. Playback uses
solved knots; the time slider pauses playback when dragged. For a custom mesh
SDF, pass `--mesh path/to/mesh.stl` alongside `--sdf` to display its geometry.
For unattended checks, `--visualization-seconds 1` closes the viewer after one
second; the default keeps it open.

When the optional viewer dependencies are present at CMake configure time,
`ctest --test-dir build -L visualization --output-on-failure` runs short,
headless smoke tests for every enabled Python lesson.

## Online references (gizmos, teleoperation)

A target that jumps (a dragged gizmo, a new waypoint) asks a controller for
unbounded forces, and an RTI step only tracks a problem close to the previous
one. `horizon.reference` filters a raw goal into a pose reference with
bounded linear and angular speed and acceleration; the generator is C++
(`horizon/reference.h`, `horizon::reference::PoseGenerator`) and runs in a
few microseconds per tick:

```python
from horizon import reference, viz

gizmo = scene.gizmo("goal", at=tool0, rotations=True)
ref = reference.Reference(viz.GizmoSource(gizmo, rotations=True), dt=dt, start=(tool0, quat0),
                          speed=.3, acceleration=.5, angular_speed=1., angular_acceleration=2.,
                          workspace=reference.Ball(shoulder, .9), max_lag=.1, max_angle=.5)
positions, quaternions = ref.preview(n)   # nodes 0..n (3 x n+1, 4 x n+1): the horizon's targets
ref.step(actual=(tool, tool_quat))        # once per tick, with the measured tool pose
```

- It lands on a static goal exactly, without overshoot: from each speed it
  brakes along the discrete stopping curve. Orientation moves along the
  shortest rotation (quaternions are (x, y, z, w), as in `framePose`).
- `preview(n)` previews the next nodes without moving: column 1 is what the
  next `step()` returns, so a warm-started RTI sees a continuous problem. A
  gizmo is assumed to stay put; a `reference.TimedSource(f)` (a function of
  time) is previewed along its future.
- `workspace` clamps the goal (`Ball`, `Box`, or any point -> point function).
- `max_lag` / `max_angle` (anti-windup) chase the goal only within that
  distance of the actual tool pose, so a target the robot cannot reach does
  not run ahead of it. The reference still obeys its limits.
- A moving goal is chased as if it would stop: at speed v the reference
  trails it by about v^2 / (2 a).

Lessons 12–13 (`--interactive`, with `--target-speed`, `--target-acceleration`
and `--target-max-lag`, default 0.1 m) and `interactive_ik.py` (`--speed`,
`--acceleration`, `--max-lag`) use it for their gizmo. With a gizmo dragged
out of reach for 4 s and back, the 0.1 m anti-windup brings lesson 13's tool
home 3 s later within 5 cm (0.55 m away without it). In C++:

```cpp
horizon::reference::PoseGenerator ref({.3, .5, 1., 2.}, dt);
ref.reset(tool, tool_q);
goal = clampToBall(goal, tool, .1);  goal_q = clampRotation(goal_q, tool_q, .5);
ref.preview(goal, goal_q, n, positions, quaternions);
ref.step(goal, goal_q);
```

## Reaching datasets

`reaching_dataset.py` generates reaching cases for the single-node IK
benchmark from the curated scenes of `reaching_scene.py`, which serve as
templates. A generated case shifts a template's obstacles and target
together and then jitters the target alone (`reaching_suites.yaml` sets the
ranges). A sample is redrawn while the start pose is closer than 3 cm to the
obstacles. A case is kept only if a witness passes the benchmark's own
feasibility test: a configuration found by the hard IK with DAQP, from the
start pose and then from random arm configurations. Every stored case is
therefore reachable by construction. Samples without a witness are dropped,
not labelled unreachable, and the header counts them. Generation is
deterministic (one random generator per case) and runs in parallel.

The dataset is JSON. Its header records the format, the generator (version,
commit, embedded config), the robot (URDF hash, q layout) and per-template
statistics. A dataset refuses to load for another robot model, because its
witnesses are configurations of the one it was generated for.
`data/reaching_v1.json` holds 199 generated cases, and
`data/reaching_curated.json` holds the 11 curated cases in the same format.

    python reaching_dataset.py generate --output data/reaching_v1.json [--count N] [--templates pillar ...]
    python reaching_dataset.py show data/reaching_v1.json
    python single_node_ik.py offline --dataset data/reaching_v1.json --all --formulation hard \
        --restarts 20 --opts '{"ilqr.initial_state_qp": "daqp"}'
    python qp_comparison.py --modes offline --dataset data/reaching_v1.json --jobs 1 \
        --configs penalty soft+daqp hard+daqp hard+proxqp hard+osqp --plot solved.png

### 6D pose targets

Each case also stores an orientation: the witness's tool orientation
(quaternion x y z w), so the full pose is reachable as well. `--pose`, in
`single_node_ik.py`, `qp_comparison.py` and `reaching_benchmark.py`, makes the
target the 7-entry pose. The residual is the native `framePoseError`
(position error and `log3` of the rotation error, checked against pinocchio
and finite differences), with the rotation part scaled by 0.2 m/rad. A pose
is reached within 1 cm and 5 degrees.

### Trajectory optimization and the report

`reaching_benchmark.py --dataset` runs the trajectory optimization (30 nodes,
3 s) on the same cases. `reaching_report.py` collects the IK and trajectory
results into one page (`index.html` with `report.json`): the share of cases
solved against time and iterations, tables per method and per template, and
videos rendered headless (`render_motion.py`, Open3D with EGL) of the IK
iterates and the optimized motions.

    python reaching_benchmark.py --dataset data/reaching_v1.json --pose --solvers ilqr --jobs 1 \
        --json to_pose.json --save to_pose_runs
    python reaching_report.py --dataset data/reaching_v1.json --out report \
        --ik position=ik_position.json --ik pose=ik_pose.json \
        --to position=to_position.json --to pose=to_pose.json \
        --trajectories pose=to_pose_runs --videos pillar-018 shelf_slot-003 --video-target pose

On `reaching_v1.json` (i7-12700): the hard IK with DAQP solved 199/199
cases, at a median of 30 ms for position targets and 18 ms for pose targets.
Trajectory iLQR, without restarts, solved 168 and 167 of 199. Most of its
misses stop against an obstacle short of the target. IPOPT with hard
constraints solved 59 and 74 of 199, nearly all of them at its 500-iteration
cap.
