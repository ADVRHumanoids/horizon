#include "horizon/device_collision.h"
#include <Kokkos_Core.hpp>
#include <Kokkos_NestedSort.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <set>

namespace horizon::collision
{
namespace
{
using Space = Kokkos::DefaultExecutionSpace;
using Memory = Space::memory_space;
using V2 = Kokkos::View<double **, Kokkos::LayoutRight, Memory>;
using V3 = Kokkos::View<double ***, Kokkos::LayoutRight, Memory>;
using R2 = Kokkos::View<double **, Kokkos::LayoutLeft, Memory>;
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
}

// One pair of events per workspace; timings include transfers on the default
// execution stream. The portable path uses fenced wall time.
struct StageTimer
{
#ifdef KOKKOS_ENABLE_CUDA
    cudaEvent_t begin{}, end{};
    static void check(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(std::string("collision CUDA timing: ") +
                                     cudaGetErrorString(status));
        }
    }
    StageTimer()
    {
        check(cudaEventCreate(&begin));
        const auto status = cudaEventCreate(&end);
        if (status != cudaSuccess)
        {
            cudaEventDestroy(begin);
            check(status);
        }
    }
    ~StageTimer()
    {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    void start()
    {
        check(cudaEventRecord(begin, Space().cuda_stream()));
    }
    double stop()
    {
        check(cudaEventRecord(end, Space().cuda_stream()));
        check(cudaEventSynchronize(end));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }
#else
    Clock::time_point begin;
    void start()
    {
        Space().fence();
        begin = Clock::now();
    }
    double stop()
    {
        Space().fence();
        return milliseconds(begin);
    }
#endif
};

KOKKOS_INLINE_FUNCTION void identity(double *p)
{
    for (int i = 0; i < 12; ++i)
    {
        p[i] = 0.;
    }
    p[0] = p[4] = p[8] = 1.;
}
KOKKOS_INLINE_FUNCTION void compose(const double *a, const double *b,
                                    double *out)
{
    for (int i = 0; i < 3; ++i)
    {
        out[9 + i] = a[9 + i];
        for (int k = 0; k < 3; ++k)
        {
            out[9 + i] += a[3 * i + k] * b[9 + k];
        }
        for (int j = 0; j < 3; ++j)
        {
            out[3 * i + j] = 0.;
            for (int k = 0; k < 3; ++k)
            {
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
            }
        }
    }
}
KOKKOS_INLINE_FUNCTION void act(const double *pose, const double *p,
                                double *out)
{
    for (int a = 0; a < 3; ++a)
    {
        out[a] = pose[9 + a];
        for (int b = 0; b < 3; ++b)
        {
            out[a] += pose[3 * a + b] * p[b];
        }
    }
}

using I1 = Kokkos::View<int *, Memory>;
using I2 = Kokkos::View<int **, Kokkos::LayoutRight, Memory>;
using Team = Kokkos::TeamPolicy<Space>::member_type;

// Rows with z = (margin - clearance) / smoothing <= this bound have residual
// and residual slope below smoothing * e^-50 and e^-50. Their Gauss-Newton
// gradient and Hessian terms are below weight * 4e-44 times squared Jacobian
// norms, far under double resolution, so derivative passes skip them. Their
// values still enter the cost.
constexpr double inactive_z = -50.;
// Residual Jacobian rows hold nv tangent columns, the residual, the scaled
// center-space gradient and both sphere indices (the second is -1 for SDF).
constexpr int row_extra = 6;

// Tangent columns of `joint` in d residual / dq for sphere `sphere`, added
// with `sign` when the joint moves it. Every joint owns its columns.
template <class JV, class TV, class SV, class CV>
KOKKOS_INLINE_FUNCTION void
jointColumns(const JV &joints, const TV &transforms, const SV &spheres,
             const CV &centers, int node, int joint, int sphere,
             const double *g, double sign, double *cols)
{
    int ancestor = spheres(sphere).joint;
    while (ancestor && ancestor != joint)
    {
        ancestor = joints(ancestor).parent;
    }
    if (!ancestor)
    {
        return;
    }
    const auto data = joints(joint);
    double pose[12], relative[3], cross[3];
    for (int a = 0; a < 12; ++a)
    {
        pose[a] = transforms(node, joint, a);
    }
    for (int a = 0; a < 3; ++a)
    {
        relative[a] = centers(node, sphere, a) - pose[9 + a];
    }
    cross[0] = relative[1] * g[2] - relative[2] * g[1];
    cross[1] = relative[2] * g[0] - relative[0] * g[2];
    cross[2] = relative[0] * g[1] - relative[1] * g[0];
    if (data.type == DeviceRobotModel::FreeFlyer)
    {
        for (int col = 0; col < 3; ++col)
        {
            for (int a = 0; a < 3; ++a)
            {
                cols[col] += sign * g[a] * pose[3 * a + col];
                cols[3 + col] += sign * cross[a] * pose[3 * a + col];
            }
        }
    }
    else if (data.type != DeviceRobotModel::Fixed)
    {
        for (int a = 0; a < 3; ++a)
        {
            double axis = 0.;
            for (int b = 0; b < 3; ++b)
            {
                axis += pose[3 * a + b] * data.axis[b];
            }
            cols[0] += sign * axis *
                (data.type == DeviceRobotModel::Prismatic ? g[a] : cross[a]);
        }
    }
}

// Joint placement times joint motion, as [R row-major | p].
template <class QV>
KOKKOS_INLINE_FUNCTION void placedJoint(const DeviceRobotModel::Joint &data,
                                        const QV &q, int node, double *placed)
{
    double motion[12];
    identity(motion);
    if (data.type == DeviceRobotModel::FreeFlyer)
    {
        const double x = q(node, data.q + 3), y = q(node, data.q + 4),
                     z = q(node, data.q + 5), t = q(node, data.q + 6);
        motion[0] = 1 - 2 * (y * y + z * z);
        motion[1] = 2 * (x * y - z * t);
        motion[2] = 2 * (x * z + y * t);
        motion[3] = 2 * (x * y + z * t);
        motion[4] = 1 - 2 * (x * x + z * z);
        motion[5] = 2 * (y * z - x * t);
        motion[6] = 2 * (x * z - y * t);
        motion[7] = 2 * (y * z + x * t);
        motion[8] = 1 - 2 * (x * x + y * y);
        for (int a = 0; a < 3; ++a)
        {
            motion[9 + a] = q(node, data.q + a);
        }
    }
    else if (data.type == DeviceRobotModel::Revolute ||
             data.type == DeviceRobotModel::Continuous)
    {
        const double cosine = data.type == DeviceRobotModel::Continuous
            ? q(node, data.q)
            : Kokkos::cos(q(node, data.q));
        const double sine = data.type == DeviceRobotModel::Continuous
            ? q(node, data.q + 1)
            : Kokkos::sin(q(node, data.q));
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                motion[3 * a + b] = (a == b ? cosine : 0.) +
                    (1 - cosine) * data.axis[a] * data.axis[b];
            }
        }
        motion[1] -= sine * data.axis[2];
        motion[2] += sine * data.axis[1];
        motion[3] += sine * data.axis[2];
        motion[5] -= sine * data.axis[0];
        motion[6] -= sine * data.axis[1];
        motion[7] += sine * data.axis[0];
    }
    else if (data.type == DeviceRobotModel::Prismatic)
    {
        for (int a = 0; a < 3; ++a)
        {
            motion[9 + a] = q(node, data.q) * data.axis[a];
        }
    }
    compose(data.placement, motion, placed);
}

// World pose of one joint, composed from the joint up to the root, so every
// (node, joint) pair is independent. Joint 0 is the universe.
template <class JV, class QV>
KOKKOS_INLINE_FUNCTION void worldPose(const JV &joints, const QV &q, int node,
                                      int joint, double *world)
{
    if (!joint)
    {
        identity(world);
        return;
    }
    placedJoint(joints(joint), q, node, world);
    for (int parent = joints(joint).parent; parent;
         parent = joints(parent).parent)
    {
        double placed[12], child[12];
        for (int a = 0; a < 12; ++a)
        {
            child[a] = world[a];
        }
        placedJoint(joints(parent), q, node, placed);
        compose(placed, child, world);
    }
}

// Clearance and its unit center-space gradient for one query: an SDF lookup
// for sphere `query < ns` when an environment grid exists, otherwise a pair.
struct Queries
{
    Kokkos::View<DeviceRobotModel::Sphere *, Memory> spheres;
    Kokkos::View<int **, Kokkos::LayoutRight, Memory> pairs;
    Kokkos::View<float *, Memory> grid;
    V3 centers;
    bool environment;
    int ns, nx, ny, nz;
    double ox, oy, oz, voxel, margin, smoothing;
    struct Result
    {
        double z, residual, g[3], clear;
        int i, other;
        bool env;
    };
    // False for out-of-grid or nonfinite queries. Exact queries skip the
    // far-pair shortcut, so `clear` (the surface distance) is always set.
    KOKKOS_INLINE_FUNCTION bool evaluate(int node, int query, Result &r,
                                         bool exact = false) const
    {
        double clear = 0.;
        r.g[0] = r.g[1] = r.g[2] = 0.;
        r.i = r.other = 0;
        r.env = environment && query < ns;
        if (r.env)
        {
            const int i = r.i = query;
            const double p[3] = {(centers(node, i, 0) - ox) / voxel,
                                 (centers(node, i, 1) - oy) / voxel,
                                 (centers(node, i, 2) - oz) / voxel};
            if (!Kokkos::isfinite(p[0]) || !Kokkos::isfinite(p[1]) ||
                !Kokkos::isfinite(p[2]) || p[0] < 0 || p[1] < 0 || p[2] < 0 ||
                p[0] > nx - 1 || p[1] > ny - 1 || p[2] > nz - 1)
            {
                return false;
            }
            const int dims[3] = {nx, ny, nz};
            int lo[3];
            double f[3];
            for (int a = 0; a < 3; ++a)
            {
                lo[a] = int(Kokkos::floor(p[a]));
                if (lo[a] > dims[a] - 2)
                {
                    lo[a] = dims[a] - 2;
                }
                f[a] = p[a] - lo[a];
            }
            for (int z = 0; z < 2; ++z)
            {
                for (int y = 0; y < 2; ++y)
                {
                    for (int x = 0; x < 2; ++x)
                    {
                        const double wx = x ? f[0] : 1 - f[0],
                                     wy = y ? f[1] : 1 - f[1],
                                     wz = z ? f[2] : 1 - f[2];
                        const double v = grid(
                            (std::size_t(lo[2] + z) * ny + lo[1] + y) * nx +
                            lo[0] + x);
                        clear += wx * wy * wz * v;
                        r.g[0] += (x ? 1. : -1.) * wy * wz * v / voxel;
                        r.g[1] += (y ? 1. : -1.) * wx * wz * v / voxel;
                        r.g[2] += (z ? 1. : -1.) * wx * wy * v / voxel;
                    }
                }
            }
            clear -= spheres(i).radius;
        }
        else
        {
            const int pair = query - (environment ? ns : 0);
            r.i = pairs(pair, 0);
            r.other = pairs(pair, 1);
            double norm = 1e-24;
            for (int a = 0; a < 3; ++a)
            {
                r.g[a] = centers(node, r.i, a) - centers(node, r.other, a);
                norm += r.g[a] * r.g[a];
            }
            // Far pairs, z < inactive_z: residual below smoothing * e^-50.
            // Skip the double-precision sqrt/exp/log1p, scarce on most GPUs.
            const double reach = spheres(r.i).radius + spheres(r.other).radius +
                margin - inactive_z * smoothing;
            if (!exact && norm > reach * reach)
            {
                r.z = inactive_z - 1.;
                r.residual = 0.;
                return true;
            }
            const double length = Kokkos::sqrt(norm);
            clear = length - spheres(r.i).radius - spheres(r.other).radius;
            for (int a = 0; a < 3; ++a)
            {
                r.g[a] /= length;
            }
        }
        r.clear = clear;
        const double z = r.z = (margin - clear) / smoothing;
        r.residual = smoothing *
            (z > 40
                 ? z
                 : (z < -40 ? Kokkos::exp(z) : Kokkos::log1p(Kokkos::exp(z))));
        return Kokkos::isfinite(r.residual);
    }
};

// Joint transforms and sphere centers. One team per node: each joint
// composes its own chain to the root, then spheres read the finished
// transforms.
template <class JV, class SV, class QV, class TV, class CV>
void runKinematics(const JV &joints, const SV &spheres, const QV &q,
                   const TV &transforms, const CV &centers, int n, int nj,
                   int ns)
{
    Kokkos::parallel_for(
        "collision device forward kinematics",
        Kokkos::TeamPolicy<Space>(n, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
            const int node = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nj),
                                 [&](int joint)
                                 {
                                     double world[12];
                                     worldPose(joints, q, node, joint, world);
                                     for (int a = 0; a < 12; ++a)
                                     {
                                         transforms(node, joint, a) = world[a];
                                     }
                                 });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ns),
                                 [&](int sphere)
                                 {
                                     double pose[12], p[3];
                                     const int joint = spheres(sphere).joint;
                                     for (int a = 0; a < 12; ++a)
                                     {
                                         pose[a] = transforms(node, joint, a);
                                     }
                                     act(pose, spheres(sphere).center, p);
                                     for (int a = 0; a < 3; ++a)
                                     {
                                         centers(node, sphere, a) = p[a];
                                     }
                                 });
        });
}

struct SharedStatistics
{
    std::mutex mutex;
    DeviceCollisionStatistics value;
};
} // namespace

struct DeviceCollisionCost::Configuration
{
    DeviceRobotModel model;
    std::shared_ptr<const SdfGrid> grid;
    std::vector<SphereDistanceFunction::Pair> pairs;
    double weight, margin, smoothing;
    int state_size, offset;
    std::shared_ptr<SharedStatistics> statistics =
        std::make_shared<SharedStatistics>();
    int outputs() const
    {
        return (grid ? int(model.spheres.size()) : 0) + int(pairs.size());
    }
    void validate(ilqr::MatrixInput states) const
    {
        const int n = states.cols(), nv = model.nv,
                  packed = nv * (nv + 1) / 2;
        if (n < 1 || states.rows() != state_size || !states.allFinite() ||
            std::uint64_t(n) * std::max(outputs(), 1 + nv + packed) >
                std::uint64_t(std::numeric_limits<int>::max()))
        {
            throw std::invalid_argument(
                "invalid device collision trajectory dimensions or values");
        }
        // Pinocchio's configuration manifold assumes normalized unit
        // quaternions.
        for (const auto &joint : model.joints)
        {
            if (joint.type == DeviceRobotModel::FreeFlyer ||
                joint.type == DeviceRobotModel::Continuous)
            {
                const int count =
                    joint.type == DeviceRobotModel::FreeFlyer ? 4 : 2;
                const int first = offset + joint.q + (count == 4 ? 3 : 0);
                for (int node = 0; node < n; ++node)
                {
                    if (std::abs(states.col(node)
                                     .segment(first, count)
                                     .squaredNorm() -
                                 1.) > 1e-6)
                    {
                        throw ilqr::EvaluationError(
                            "device collision requires normalized joint "
                            "configurations");
                    }
                }
            }
        }
    }
};

struct DeviceCollisionCost::Impl
{
    Kokkos::View<DeviceRobotModel::Joint *, Memory> joints;
    Kokkos::View<DeviceRobotModel::Sphere *, Memory> spheres;
    Kokkos::View<int **, Kokkos::LayoutRight, Memory> pairs;
    Kokkos::View<float *, Memory> grid;
    Kokkos::View<int, Memory> error;
    V2 q;
    R2 result;
    V3 transforms, centers, jac;
    // Derivative passes compact the rows that can contribute per node.
    I1 active_count;
    I2 active;
    V2::HostMirror host_q;
    R2::HostMirror host_result;
    ilqr::Vector values;
    ilqr::Matrix gradients, hessians;
    // Step control: tangent directions, sphere velocities, the distances at
    // the last stepLimit point and per-node minima.
    V2 directions, base;
    V3 velocities;
    Kokkos::View<double *, Memory> node_alpha;
    I1 node_query;
    int base_nodes = 0;
    bool base_ready = false;
    StageTimer timer;
    int nodes = 0, tile = 0;
    bool ready = false, derivatives = false;
    std::uint64_t bytes = 0;
    explicit Impl(const Configuration &c)
    {
        if (!Kokkos::is_initialized())
        {
            throw std::logic_error(
                "initialize Kokkos before creating a device collision cost");
        }
        joints = decltype(joints)("robot joints", c.model.joints.size());
        spheres = decltype(spheres)("local spheres", c.model.spheres.size());
        pairs = decltype(pairs)("self pairs", c.pairs.size(), 2);
        grid = decltype(grid)("sdf", c.grid ? c.grid->values().size() : 0);
        auto hj = Kokkos::create_mirror_view(joints);
        auto hs = Kokkos::create_mirror_view(spheres);
        auto hp = Kokkos::create_mirror_view(pairs);
        auto hg = Kokkos::create_mirror_view(grid);
        for (std::size_t i = 0; i < c.model.joints.size(); ++i)
        {
            hj(i) = c.model.joints[i];
        }
        for (std::size_t i = 0; i < c.model.spheres.size(); ++i)
        {
            hs(i) = c.model.spheres[i];
        }
        for (std::size_t i = 0; i < c.pairs.size(); ++i)
        {
            hp(i, 0) = c.pairs[i].first;
            hp(i, 1) = c.pairs[i].second;
        }
        if (c.grid)
        {
            for (std::size_t i = 0; i < c.grid->values().size(); ++i)
            {
                hg(i) = c.grid->values()[i];
            }
        }
        Kokkos::deep_copy(joints, hj);
        Kokkos::deep_copy(spheres, hs);
        Kokkos::deep_copy(pairs, hp);
        Kokkos::deep_copy(grid, hg);
        error = decltype(error)("collision status");
    }
    void resize(int n, const Configuration &c, bool deriv)
    {
        const int nv = c.model.nv, packed = nv * (nv + 1) / 2;
        if (nodes != n)
        {
            nodes = n;
            q = V2("configurations", n, c.model.nq);
            host_q = Kokkos::create_mirror_view(q);
            transforms = V3("joint transforms", n, c.model.joints.size(), 12);
            centers = V3("world centers", n, c.model.spheres.size(), 3);
            values.resize(n);
            jac = V3();
            result = R2();
            active_count = I1();
            active = I2();
        }
        const int columns = deriv ? 1 + nv + packed : 1;
        if (result.extent(1) < std::size_t(columns))
        {
            result = R2("cost contributions", n, columns);
            host_result = Kokkos::create_mirror_view(result);
        }
        if (deriv && !jac.extent(0))
        {
            // The 64 MiB budget covers the row compaction lists and the
            // residual Jacobian tile.
            const std::size_t budget = 64u * 1024u * 1024u,
                              lists =
                                  std::size_t(n) * c.outputs() * sizeof(int);
            const std::size_t rows = budget > lists ? (budget - lists) /
                    (std::size_t(n) * (nv + row_extra) * sizeof(double))
                                                    : 0;
            if (rows < 1)
            {
                throw std::invalid_argument("one collision query tile exceeds "
                                            "the 64 MiB workspace budget");
            }
            tile = std::min<std::size_t>(c.outputs(), rows);
            jac = V3("resident residual Jacobians", n, tile, nv + row_extra);
            active_count = I1("active collision rows", n);
            active = I2("active collision queries", n, c.outputs());
            gradients.resize(nv, n);
            hessians.resize(packed, n);
        }
        // Value-only passes retain an existing derivative workspace for reuse.
        bytes = joints.span() * sizeof(DeviceRobotModel::Joint) +
            spheres.span() * sizeof(DeviceRobotModel::Sphere) +
            pairs.span() * sizeof(int) + grid.span() * sizeof(float) +
            sizeof(int) + active_count.span() * sizeof(int) +
            active.span() * sizeof(int) +
            (q.span() + transforms.span() + centers.span() + jac.span() +
             result.span()) *
                sizeof(double);
    }
    // Upload configurations and compute joint transforms and sphere centers.
    void kinematics(const Configuration &c, ilqr::MatrixInput states)
    {
        const int n = states.cols(), nq = c.model.nq,
                  ns = c.model.spheres.size(), nj = c.model.joints.size();
        for (int node = 0; node < n; ++node)
        {
            for (int a = 0; a < nq; ++a)
            {
                host_q(node, a) = states(c.offset + a, node);
            }
        }
        Kokkos::deep_copy(q, host_q);
        Kokkos::deep_copy(error, 0);
        runKinematics(joints, spheres, q, transforms, centers, n, nj, ns);
    }
    Queries queries(const Configuration &c) const
    {
        Queries out;
        out.spheres = spheres;
        out.pairs = pairs;
        out.grid = grid;
        out.centers = centers;
        out.environment = bool(c.grid);
        out.ns = c.model.spheres.size();
        out.nx = out.environment ? c.grid->dimensions().x() : 0;
        out.ny = out.environment ? c.grid->dimensions().y() : 0;
        out.nz = out.environment ? c.grid->dimensions().z() : 0;
        out.ox = out.environment ? c.grid->origin().x() : 0.;
        out.oy = out.environment ? c.grid->origin().y() : 0.;
        out.oz = out.environment ? c.grid->origin().z() : 0.;
        out.voxel = out.environment ? c.grid->voxelSize() : 1.;
        out.margin = c.margin;
        out.smoothing = c.smoothing;
        return out;
    }
    void check(int node, bool deriv) const
    {
        if (!ready || node < 0 || node >= nodes || (deriv && !derivatives))
        {
            throw std::logic_error(
                "device collision result unavailable for this pass");
        }
    }
};

namespace
{
// Topology, indexing and geometry checks shared by the device cost and
// constraint; resolves state_size 0 to nq.
void validateDeviceModel(const DeviceRobotModel &model,
                         const std::shared_ptr<const SdfGrid> &grid,
                         const std::vector<SphereDistanceFunction::Pair> &pairs,
                         double margin, double smoothing, int &state_size,
                         int offset)
{
    if (model.nq < 1 || model.nv < 1 || model.nv > 1024 ||
        model.joints.empty() || offset < 0)
    {
        throw std::invalid_argument("invalid device robot dimensions");
    }
    if (!state_size)
    {
        state_size = model.nq;
    }
    if (state_size < model.nq || offset > state_size - model.nq)
    {
        throw std::invalid_argument(
            "configuration block exceeds the stored state");
    }
    std::vector<double> radii;
    std::set<int> q_indices, v_indices;
    for (std::size_t i = 0; i < model.joints.size(); ++i)
    {
        const auto &j = model.joints[i];
        if ((i && (j.parent < 0 || j.parent >= int(i))) ||
            (!i && (j.parent || j.type != DeviceRobotModel::Fixed)) ||
            j.type < DeviceRobotModel::Fixed ||
            j.type > DeviceRobotModel::Continuous)
        {
            throw std::invalid_argument("invalid device robot topology");
        }
        const int nq = j.type == DeviceRobotModel::Fixed
            ? 0
            : (j.type == DeviceRobotModel::FreeFlyer
                   ? 7
                   : (j.type == DeviceRobotModel::Continuous ? 2 : 1));
        const int nv = j.type == DeviceRobotModel::Fixed
            ? 0
            : (j.type == DeviceRobotModel::FreeFlyer ? 6 : 1);
        if (j.q < 0 || j.v < 0 || j.q > model.nq - nq || j.v > model.nv - nv)
        {
            throw std::invalid_argument("invalid device joint indices");
        }
        for (int a = 0; a < nq; ++a)
        {
            if (!q_indices.insert(j.q + a).second)
            {
                throw std::invalid_argument(
                    "overlapping device configuration indices");
            }
        }
        for (int a = 0; a < nv; ++a)
        {
            if (!v_indices.insert(j.v + a).second)
            {
                throw std::invalid_argument(
                    "overlapping device tangent indices");
            }
        }
        for (double x : j.placement)
        {
            if (!std::isfinite(x))
            {
                throw std::invalid_argument("nonfinite joint placement");
            }
        }
        double norm = 0.;
        for (double x : j.axis)
        {
            if (!std::isfinite(x))
            {
                throw std::invalid_argument("nonfinite joint axis");
            }
            norm += x * x;
        }
        if (nv == 1 && std::abs(norm - 1.) > 1e-10)
        {
            throw std::invalid_argument("device joint axis must be normalized");
        }
    }
    if (q_indices.size() != std::size_t(model.nq) ||
        v_indices.size() != std::size_t(model.nv))
    {
        throw std::invalid_argument("incomplete device joint indexing");
    }
    for (const auto &s : model.spheres)
    {
        if (s.joint < 0 || s.joint >= int(model.joints.size()))
        {
            throw std::invalid_argument("invalid sphere parent");
        }
        for (double x : s.center)
        {
            if (!std::isfinite(x))
            {
                throw std::invalid_argument("nonfinite sphere center");
            }
        }
        radii.push_back(s.radius);
    }
    std::vector<std::shared_ptr<const DistanceField>> fields;
    if (grid)
    {
        fields.push_back(grid);
    }
    SphereDistanceFunction validate(radii, fields, pairs, margin, smoothing);
}
} // namespace

DeviceCollisionCost::DeviceCollisionCost(
    DeviceRobotModel model, std::shared_ptr<const SdfGrid> grid,
    std::vector<SphereDistanceFunction::Pair> pairs, double weight,
    double margin, double smoothing, int state_size, int offset)
{
    if (!Kokkos::is_initialized())
    {
        throw std::logic_error(
            "initialize Kokkos before creating a device collision cost");
    }
    if (!std::isfinite(weight) || weight < 0)
    {
        throw std::invalid_argument("invalid device collision weight");
    }
    validateDeviceModel(model, grid, pairs, margin, smoothing, state_size,
                        offset);
    auto c = std::make_shared<Configuration>();
    c->model = std::move(model);
    c->grid = std::move(grid);
    c->pairs = std::move(pairs);
    c->weight = weight;
    c->margin = margin;
    c->smoothing = smoothing;
    c->state_size = state_size;
    c->offset = offset;
    _configuration = c;
    _impl = std::make_unique<Impl>(*c);
}
DeviceCollisionCost::DeviceCollisionCost(std::shared_ptr<const Configuration> c)
    : _configuration(std::move(c)),
      _impl(std::make_unique<Impl>(*_configuration))
{
}
DeviceCollisionCost::~DeviceCollisionCost() = default;
std::unique_ptr<ilqr::BatchedCost> DeviceCollisionCost::clone() const
{
    return std::unique_ptr<ilqr::BatchedCost>(
        new DeviceCollisionCost(_configuration));
}
int DeviceCollisionCost::stateSize() const
{
    return _configuration->state_size;
}
int DeviceCollisionCost::tangentSize() const
{
    return _configuration->model.nv;
}
const char *DeviceCollisionCost::executionSpace()
{
    return Space::name();
}
double DeviceCollisionCost::value(int node) const
{
    _impl->check(node, false);
    return _impl->values[node];
}
ilqr::Input DeviceCollisionCost::gradient(int node) const
{
    _impl->check(node, true);
    return _impl->gradients.col(node);
}
ilqr::Input DeviceCollisionCost::packedHessian(int node) const
{
    _impl->check(node, true);
    return _impl->hessians.col(node);
}
DeviceCollisionStatistics DeviceCollisionCost::statistics() const
{
    std::lock_guard lock(_configuration->statistics->mutex);
    return _configuration->statistics->value;
}
void DeviceCollisionCost::resetStatistics()
{
    std::lock_guard lock(_configuration->statistics->mutex);
    _configuration->statistics->value = {};
}

void DeviceCollisionCost::prepare(ilqr::MatrixInput states, bool derivatives)
{
    const auto start = Clock::now();
    const auto &c = *_configuration;
    auto &w = *_impl;
    w.ready = false;
    const int n = states.cols(), nq = c.model.nq, nv = c.model.nv,
              ns = c.model.spheres.size(), nj = c.model.joints.size();
    const int outputs = c.outputs(), packed = nv * (nv + 1) / 2;
    c.validate(states);
    w.resize(n, c, derivatives);
    DeviceCollisionStatistics stat;
    const int result_columns = derivatives ? 1 + nv + packed : 1;
    auto active_result = Kokkos::subview(w.result, Kokkos::ALL(),
                                         std::make_pair(0, result_columns));
    auto active_host_result = Kokkos::subview(
        w.host_result, Kokkos::ALL(), std::make_pair(0, result_columns));
    // Upload and kinematics are timed together.
    w.timer.start();
    w.kinematics(c, states);
    stat.kinematics_ms = w.timer.stop();
    ++stat.kernel_launches;
    const auto joints = w.joints;
    const auto spheres = w.spheres;
    const auto transforms = w.transforms;
    const auto centers = w.centers;
    const auto error = w.error;
    const auto jac = w.jac;
    const auto result = w.result;
    const auto count = w.active_count;
    const auto active = w.active;
    const Queries queries = w.queries(c);
    const double weight = c.weight;
    // One team per node: reduce the cost over every query and, for
    // derivatives, collect the contributing rows. Sorting the few collected
    // indices keeps the reduction order, and so the results, deterministic.
    w.timer.start();
    Kokkos::parallel_for(
        "collision device residuals",
        Kokkos::TeamPolicy<Space>(n, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
            const int node = team.league_rank();
            if (derivatives)
            {
                Kokkos::single(Kokkos::PerTeam(team),
                               [&]()
                               {
                                   count(node) = 0;
                               });
                team.team_barrier();
            }
            double sum = 0.;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, outputs),
                [&](int query, double &partial)
                {
                    Queries::Result r;
                    if (!queries.evaluate(node, query, r))
                    {
                        Kokkos::atomic_exchange(&error(), 1);
                        return;
                    }
                    partial += r.residual * r.residual;
                    if (derivatives && r.z > inactive_z)
                    {
                        active(node,
                               Kokkos::atomic_fetch_add(&count(node), 1)) =
                            query;
                    }
                },
                sum);
            if (derivatives)
            {
                team.team_barrier();
                Kokkos::Experimental::sort_team(
                    team,
                    Kokkos::subview(active, node,
                                    Kokkos::make_pair(0, count(node))));
            }
            Kokkos::single(Kokkos::PerTeam(team),
                           [&]()
                           {
                               result(node, 0) = .5 * weight * sum;
                           });
        });
    stat.queries_ms = w.timer.stop();
    ++stat.kernel_launches;
    // Derivatives, one team per node over compacted rows, in tiles that fit
    // the Jacobian workspace: row geometry, then one (row, joint) item per
    // owned column block, then the Gauss-Newton gradient and packed Hessian.
    for (int first = 0; derivatives && first < outputs; first += w.tile)
    {
        const int rows = std::min(w.tile, outputs - first);
        w.timer.start();
        Kokkos::parallel_for(
            "collision device tangent derivatives",
            Kokkos::TeamPolicy<Space>(n, Kokkos::AUTO),
            KOKKOS_LAMBDA(const Team &team) {
                const int node = team.league_rank();
                const int used =
                    Kokkos::max(0, Kokkos::min(rows, count(node) - first));
                if (!used && first)
                {
                    return;
                }
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, used),
                    [&](int row)
                    {
                        Queries::Result r;
                        queries.evaluate(node, active(node, first + row), r);
                        const double e =
                            Kokkos::exp(r.z >= 0 ? -Kokkos::fmin(r.z, 700.)
                                                 : Kokkos::fmax(r.z, -700.));
                        const double scale =
                            r.z >= 0 ? -1. / (1. + e) : -e / (1. + e);
                        for (int col = 0; col < nv; ++col)
                        {
                            jac(node, row, col) = 0.;
                        }
                        jac(node, row, nv) = r.residual;
                        for (int a = 0; a < 3; ++a)
                        {
                            jac(node, row, nv + 1 + a) = scale * r.g[a];
                        }
                        jac(node, row, nv + 4) = r.i;
                        jac(node, row, nv + 5) = r.env ? -1 : r.other;
                    });
                team.team_barrier();
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, used * (nj - 1)),
                    [&](int item)
                    {
                        const int row = item / (nj - 1),
                                  joint = 1 + item % (nj - 1);
                        const auto type = joints(joint).type;
                        if (type == DeviceRobotModel::Fixed)
                        {
                            return;
                        }
                        const double g[3] = {jac(node, row, nv + 1),
                                             jac(node, row, nv + 2),
                                             jac(node, row, nv + 3)};
                        const int i = int(jac(node, row, nv + 4)),
                                  other = int(jac(node, row, nv + 5));
                        double cols[6] = {0., 0., 0., 0., 0., 0.};
                        jointColumns(joints, transforms, spheres, centers, node,
                                     joint, i, g, 1., cols);
                        if (other >= 0)
                        {
                            jointColumns(joints, transforms, spheres, centers,
                                         node, joint, other, g, -1., cols);
                        }
                        const int width =
                            type == DeviceRobotModel::FreeFlyer ? 6 : 1;
                        for (int col = 0; col < width; ++col)
                        {
                            jac(node, row, joints(joint).v + col) = cols[col];
                        }
                    });
                team.team_barrier();
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, nv + packed),
                    [&](int index)
                    {
                        const int entry = 1 + index;
                        int a = nv, b = nv;
                        if (entry <= nv)
                        {
                            a = entry - 1;
                        }
                        else
                        {
                            int k = entry - 1 - nv;
                            a = 0;
                            while (k >= nv - a)
                            {
                                k -= nv - a;
                                ++a;
                            }
                            b = a + k;
                        }
                        double sum = 0.;
                        for (int row = 0; row < used; ++row)
                        {
                            sum += jac(node, row, a) * jac(node, row, b);
                        }
                        result(node, entry) =
                            (first ? result(node, entry) : 0.) + weight * sum;
                    });
            });
        stat.accumulation_ms += w.timer.stop();
        ++stat.kernel_launches;
    }
    w.timer.start();
    Kokkos::deep_copy(active_host_result, active_result);
    int failed = 0;
    Kokkos::deep_copy(failed, w.error);
    stat.download_ms = w.timer.stop();
    if (failed)
    {
        throw ilqr::EvaluationError(
            "device collision query failed (out of grid or nonfinite)");
    }
    for (int node = 0; node < n; ++node)
    {
        w.values[node] = w.host_result(node, 0);
        if (derivatives)
        {
            for (int a = 0; a < nv; ++a)
            {
                w.gradients(a, node) = w.host_result(node, 1 + a);
            }
            for (int a = 0; a < packed; ++a)
            {
                w.hessians(a, node) = w.host_result(node, 1 + nv + a);
            }
        }
    }
    if (!w.values.allFinite() ||
        (derivatives && (!w.gradients.allFinite() || !w.hessians.allFinite())))
    {
        throw ilqr::EvaluationError("nonfinite device collision contribution");
    }
    w.derivatives = derivatives;
    w.ready = true;
    stat.nodes = n;
    stat.value_batches = derivatives ? 0 : 1;
    stat.derivative_batches = derivatives ? 1 : 0;
    stat.sdf_queries = c.grid ? std::uint64_t(n) * ns : 0;
    stat.self_queries = std::uint64_t(n) * c.pairs.size();
    stat.upload_bytes = std::uint64_t(n) * nq * sizeof(double);
    stat.download_bytes = std::uint64_t(n) *
            (derivatives ? 1 + nv + packed : 1) * sizeof(double) +
        sizeof(int);
    stat.device_bytes = w.bytes;
    stat.prepare_ms = milliseconds(start);
    std::lock_guard lock(c.statistics->mutex);
    auto &s = c.statistics->value;
    s.value_batches += stat.value_batches;
    s.derivative_batches += stat.derivative_batches;
    s.nodes += stat.nodes;
    s.sdf_queries += stat.sdf_queries;
    s.self_queries += stat.self_queries;
    s.upload_bytes += stat.upload_bytes;
    s.download_bytes += stat.download_bytes;
    s.kernel_launches += stat.kernel_launches;
    s.device_bytes = std::max(s.device_bytes, stat.device_bytes);
    s.prepare_ms += stat.prepare_ms;
    s.upload_ms += stat.upload_ms;
    s.kinematics_ms += stat.kinematics_ms;
    s.queries_ms += stat.queries_ms;
    s.accumulation_ms += stat.accumulation_ms;
    s.download_ms += stat.download_ms;
}

namespace
{
// World velocity of every sphere center along tangent direction dq, summed
// over the joints that move it (the columns of jointColumns, applied).
template <class JV, class TV, class SV, class CV, class DV, class VV>
KOKKOS_INLINE_FUNCTION void sphereVelocity(const JV &joints,
                                           const TV &transforms,
                                           const SV &spheres, const CV &centers,
                                           const DV &dq, const VV &velocities,
                                           int node, int sphere)
{
    double vel[3] = {0., 0., 0.};
    for (int joint = spheres(sphere).joint; joint;
         joint = joints(joint).parent)
    {
        const auto data = joints(joint);
        if (data.type == DeviceRobotModel::Fixed)
        {
            continue;
        }
        double pose[12], rel[3];
        for (int a = 0; a < 12; ++a)
        {
            pose[a] = transforms(node, joint, a);
        }
        for (int a = 0; a < 3; ++a)
        {
            rel[a] = centers(node, sphere, a) - pose[9 + a];
        }
        double lin[3] = {0., 0., 0.}, ang[3] = {0., 0., 0.};
        if (data.type == DeviceRobotModel::FreeFlyer)
        {
            // Local-frame twist: linear then angular, rotated to world.
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                {
                    lin[a] += pose[3 * a + b] * dq(node, data.v + b);
                    ang[a] += pose[3 * a + b] * dq(node, data.v + 3 + b);
                }
            }
        }
        else
        {
            double axis[3];
            for (int a = 0; a < 3; ++a)
            {
                axis[a] = 0.;
                for (int b = 0; b < 3; ++b)
                {
                    axis[a] += pose[3 * a + b] * data.axis[b];
                }
            }
            const double rate = dq(node, data.v);
            for (int a = 0; a < 3; ++a)
            {
                (data.type == DeviceRobotModel::Prismatic ? lin : ang)[a] =
                    rate * axis[a];
            }
        }
        vel[0] += lin[0] + ang[1] * rel[2] - ang[2] * rel[1];
        vel[1] += lin[1] + ang[2] * rel[0] - ang[0] * rel[2];
        vel[2] += lin[2] + ang[0] * rel[1] - ang[1] * rel[0];
    }
    for (int a = 0; a < 3; ++a)
    {
        velocities(node, sphere, a) = vel[a];
    }
}
} // namespace

ilqr::BatchedCost::StepLimit
DeviceCollisionCost::stepLimit(ilqr::MatrixInput states,
                               ilqr::MatrixInput directions, double tau,
                               double allowance)
{
    const auto &c = *_configuration;
    auto &w = *_impl;
    const int n = states.cols(), nv = c.model.nv, ns = c.model.spheres.size(),
              outputs = c.outputs();
    w.base_ready = false;
    if (!(tau > 0 && tau <= 1) || !(allowance >= 0) ||
        !std::isfinite(allowance) || directions.rows() != nv ||
        directions.cols() != n || !directions.allFinite())
    {
        throw std::invalid_argument(
            "invalid collision step limit direction or parameters");
    }
    c.validate(states);
    // A value-only resize keeps the derivative workspace of the last prepare.
    w.resize(n, c, false);
    if (w.base.extent(0) != std::size_t(n) ||
        w.base.extent(1) != std::size_t(outputs))
    {
        w.directions = V2("step directions", n, nv);
        w.base = V2("step base distances", n, outputs);
        w.velocities = V3("sphere velocities", n, ns, 3);
        w.node_alpha = decltype(w.node_alpha)("node step limits", n);
        w.node_query = I1("node step limit items", n);
    }
    w.kinematics(c, states);
    auto host_directions = Kokkos::create_mirror_view(w.directions);
    for (int node = 0; node < n; ++node)
    {
        for (int a = 0; a < nv; ++a)
        {
            host_directions(node, a) = directions(a, node);
        }
    }
    Kokkos::deep_copy(w.directions, host_directions);
    const auto joints = w.joints;
    const auto spheres = w.spheres;
    const auto transforms = w.transforms;
    const auto centers = w.centers;
    const auto dq = w.directions;
    const auto velocities = w.velocities;
    const auto base = w.base;
    const auto node_alpha = w.node_alpha;
    const auto node_query = w.node_query;
    const auto error = w.error;
    const Queries queries = w.queries(c);
    using Min = Kokkos::MinLoc<double, int, Space>;
    Kokkos::parallel_for(
        "collision device step limit",
        Kokkos::TeamPolicy<Space>(n, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
            const int node = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ns),
                                 [&](int sphere)
                                 {
                                     sphereVelocity(joints, transforms, spheres,
                                                    centers, dq, velocities,
                                                    node, sphere);
                                 });
            team.team_barrier();
            Min::value_type best;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, outputs),
                [&](int query, Min::value_type &partial)
                {
                    Queries::Result r;
                    if (!queries.evaluate(node, query, r, true))
                    {
                        Kokkos::atomic_exchange(&error(), 1);
                        return;
                    }
                    base(node, query) = r.clear;
                    double rate = 0.;
                    for (int a = 0; a < 3; ++a)
                    {
                        rate += r.g[a] *
                            (velocities(node, r.i, a) -
                             (r.env ? 0. : velocities(node, r.other, a)));
                    }
                    if (rate < 0)
                    {
                        const double alpha =
                            tau * (Kokkos::fmax(r.clear, 0.) + allowance) /
                            -rate;
                        if (alpha < partial.val)
                        {
                            partial.val = alpha;
                            partial.loc = query;
                        }
                    }
                },
                Min(best));
            Kokkos::single(Kokkos::PerTeam(team),
                           [&]()
                           {
                               node_alpha(node) = best.val;
                               node_query(node) = best.loc;
                           });
        });
    auto host_alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                          w.node_alpha);
    auto host_query = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                          w.node_query);
    int failed = 0;
    Kokkos::deep_copy(failed, w.error);
    if (failed)
    {
        throw ilqr::EvaluationError(
            "device collision query failed (out of grid or nonfinite)");
    }
    StepLimit limit;
    for (int node = 0; node < n; ++node)
    {
        // Reductions without an approaching item return the identity (max).
        if (host_alpha(node) < limit.alpha &&
            host_alpha(node) < std::numeric_limits<double>::max())
        {
            limit.alpha = host_alpha(node);
            limit.node = node;
            limit.query = host_query(node);
        }
    }
    w.base_nodes = n;
    w.base_ready = true;
    return limit;
}

bool DeviceCollisionCost::stepAdmissible(ilqr::MatrixInput states, double tau,
                                         double allowance)
{
    const auto &c = *_configuration;
    auto &w = *_impl;
    const int n = states.cols(), outputs = c.outputs();
    if (!w.base_ready || n != w.base_nodes)
    {
        throw std::logic_error(
            "collision step check requires a step limit on the same nodes");
    }
    if (!(tau > 0 && tau <= 1) || !(allowance >= 0) ||
        !std::isfinite(allowance))
    {
        throw std::invalid_argument("invalid collision step parameters");
    }
    c.validate(states);
    w.resize(n, c, false);
    w.kinematics(c, states);
    const auto base = w.base;
    const auto error = w.error;
    const Queries queries = w.queries(c);
    int violations = 0;
    Kokkos::parallel_reduce(
        "collision device step check",
        Kokkos::MDRangePolicy<Space, Kokkos::Rank<2>>({0, 0}, {n, outputs}),
        KOKKOS_LAMBDA(int node, int query, int &partial) {
            Queries::Result r;
            if (!queries.evaluate(node, query, r, true))
            {
                Kokkos::atomic_exchange(&error(), 1);
                return;
            }
            const double d = base(node, query),
                         b = Kokkos::fmin(d, 0.) - allowance;
            if (r.clear < b + (1 - tau) * (d - b))
            {
                ++partial;
            }
        },
        violations);
    int failed = 0;
    Kokkos::deep_copy(failed, w.error);
    // A trial outside the grid cannot be certified either.
    return !failed && !violations;
}

ilqr::Matrix DeviceCollisionCost::distances(ilqr::MatrixInput states)
{
    const auto &c = *_configuration;
    auto &w = *_impl;
    const int n = states.cols(), outputs = c.outputs();
    c.validate(states);
    w.resize(n, c, false);
    w.kinematics(c, states);
    R2 out("collision distances", outputs, n);
    const auto error = w.error;
    const Queries queries = w.queries(c);
    Kokkos::parallel_for(
        "collision device distances",
        Kokkos::MDRangePolicy<Space, Kokkos::Rank<2>>({0, 0}, {n, outputs}),
        KOKKOS_LAMBDA(int node, int query) {
            Queries::Result r;
            if (!queries.evaluate(node, query, r, true))
            {
                Kokkos::atomic_exchange(&error(), 1);
                return;
            }
            out(query, node) = r.clear;
        });
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    int failed = 0;
    Kokkos::deep_copy(failed, w.error);
    if (failed)
    {
        throw ilqr::EvaluationError(
            "device collision query failed (out of grid or nonfinite)");
    }
    ilqr::Matrix result(outputs, n);
    for (int node = 0; node < n; ++node)
    {
        for (int query = 0; query < outputs; ++query)
        {
            result(query, node) = host(query, node);
        }
    }
    return result;
}
} // namespace horizon::collision

// ---------------------------------------------------------------------------
// Collision constraint rows on the device
// ---------------------------------------------------------------------------
namespace horizon::collision
{
struct DeviceCollisionConstraint::Configuration
{
    DeviceRobotModel model;
    std::shared_ptr<const SdfGrid> grid;
    std::vector<SphereDistanceFunction::Pair> pairs;
    // CSR: the queries of row r are queries[offsets[r] .. offsets[r + 1])
    std::vector<int> offsets, queries;
    double sharpness;
    int state_size, offset;
    std::shared_ptr<SharedStatistics> statistics =
        std::make_shared<SharedStatistics>();
    int outputs() const
    {
        return (grid ? int(model.spheres.size()) : 0) + int(pairs.size());
    }
    int rows() const
    {
        return int(offsets.size()) - 1;
    }
};

struct DeviceCollisionConstraint::Impl
{
    Kokkos::View<DeviceRobotModel::Joint *, Memory> joints;
    Kokkos::View<DeviceRobotModel::Sphere *, Memory> spheres;
    Kokkos::View<int **, Kokkos::LayoutRight, Memory> pairs;
    Kokkos::View<float *, Memory> grid;
    I1 offsets, queries;
    Kokkos::View<int, Memory> error;
    V2 q, values;
    V3 transforms, centers, jac;
    I1 count;
    I2 active;
    V2::HostMirror host_q, host_values;
    V3::HostMirror host_jac;
    I1::HostMirror host_count;
    I2::HostMirror host_active;
    ilqr::Matrix values_matrix;             // rows x nodes
    std::vector<ilqr::Matrix> jacobians;    // per node, rows x nv (top used)
    std::vector<std::vector<int>> lists;    // per node, rows with a Jacobian
    int nodes = 0;
    bool ready = false, derivatives = false;

    explicit Impl(const Configuration &c)
    {
        if (!Kokkos::is_initialized())
        {
            throw std::logic_error(
                "initialize Kokkos before creating a device collision "
                "constraint");
        }
        joints = decltype(joints)("robot joints", c.model.joints.size());
        spheres = decltype(spheres)("local spheres", c.model.spheres.size());
        pairs = decltype(pairs)("self pairs", c.pairs.size(), 2);
        grid = decltype(grid)("sdf", c.grid ? c.grid->values().size() : 0);
        offsets = I1("row offsets", c.offsets.size());
        queries = I1("row queries", c.queries.size());
        auto hj = Kokkos::create_mirror_view(joints);
        auto hs = Kokkos::create_mirror_view(spheres);
        auto hp = Kokkos::create_mirror_view(pairs);
        auto hg = Kokkos::create_mirror_view(grid);
        auto ho = Kokkos::create_mirror_view(offsets);
        auto hq = Kokkos::create_mirror_view(queries);
        for (std::size_t i = 0; i < c.model.joints.size(); ++i)
            hj(i) = c.model.joints[i];
        for (std::size_t i = 0; i < c.model.spheres.size(); ++i)
            hs(i) = c.model.spheres[i];
        for (std::size_t i = 0; i < c.pairs.size(); ++i)
        {
            hp(i, 0) = c.pairs[i].first;
            hp(i, 1) = c.pairs[i].second;
        }
        if (c.grid)
            for (std::size_t i = 0; i < c.grid->values().size(); ++i)
                hg(i) = c.grid->values()[i];
        for (std::size_t i = 0; i < c.offsets.size(); ++i)
            ho(i) = c.offsets[i];
        for (std::size_t i = 0; i < c.queries.size(); ++i)
            hq(i) = c.queries[i];
        Kokkos::deep_copy(joints, hj);
        Kokkos::deep_copy(spheres, hs);
        Kokkos::deep_copy(pairs, hp);
        Kokkos::deep_copy(grid, hg);
        Kokkos::deep_copy(offsets, ho);
        Kokkos::deep_copy(queries, hq);
        error = decltype(error)("collision status");
    }
    void resize(int n, const Configuration &c)
    {
        if (nodes == n)
            return;
        nodes = n;
        const int rows = c.rows(), nv = c.model.nv;
        q = V2("configurations", n, c.model.nq);
        host_q = Kokkos::create_mirror_view(q);
        transforms = V3("joint transforms", n, c.model.joints.size(), 12);
        centers = V3("world centers", n, c.model.spheres.size(), 3);
        values = V2("row values", n, rows);
        host_values = Kokkos::create_mirror_view(values);
        jac = V3("row jacobians", rows, n, nv); // slot-major
        host_jac = Kokkos::create_mirror_view(jac);
        count = I1("rows with jacobians", n);
        host_count = Kokkos::create_mirror_view(count);
        active = I2("rows with jacobians", n, rows);
        host_active = Kokkos::create_mirror_view(active);
        values_matrix.resize(rows, n);
        jacobians.assign(n, ilqr::Matrix(rows, nv));
        lists.assign(n, {});
    }
    Queries makeQueries(const Configuration &c) const
    {
        Queries out;
        out.spheres = spheres;
        out.pairs = pairs;
        out.grid = grid;
        out.centers = centers;
        out.environment = bool(c.grid);
        out.ns = c.model.spheres.size();
        out.nx = out.environment ? c.grid->dimensions().x() : 0;
        out.ny = out.environment ? c.grid->dimensions().y() : 0;
        out.nz = out.environment ? c.grid->dimensions().z() : 0;
        out.ox = out.environment ? c.grid->origin().x() : 0.;
        out.oy = out.environment ? c.grid->origin().y() : 0.;
        out.oz = out.environment ? c.grid->origin().z() : 0.;
        out.voxel = out.environment ? c.grid->voxelSize() : 1.;
        out.margin = 0.;
        out.smoothing = 1.;
        return out;
    }
    void check(int node, bool deriv) const
    {
        if (!ready || node < 0 || node >= nodes || (deriv && !derivatives))
        {
            throw std::logic_error(
                "device collision constraint result unavailable for this "
                "pass");
        }
    }
};

DeviceCollisionConstraint::DeviceCollisionConstraint(
    DeviceRobotModel model, std::shared_ptr<const SdfGrid> grid,
    std::vector<SphereDistanceFunction::Pair> pairs,
    std::vector<std::vector<int>> groups, double sharpness, int state_size,
    int offset)
{
    if (!Kokkos::is_initialized())
    {
        throw std::logic_error("initialize Kokkos before creating a device "
                               "collision constraint");
    }
    validateDeviceModel(model, grid, pairs, 0., 1., state_size, offset);
    if (!(sharpness > 0) || !std::isfinite(sharpness))
    {
        throw std::invalid_argument(
            "collision constraint sharpness must be positive and finite");
    }
    auto c = std::make_shared<Configuration>();
    c->model = std::move(model);
    c->grid = std::move(grid);
    c->pairs = std::move(pairs);
    c->sharpness = sharpness;
    c->state_size = state_size;
    c->offset = offset;
    const int outputs = c->outputs();
    if (outputs < 1)
    {
        throw std::invalid_argument("collision constraint without queries");
    }
    if (groups.empty())
    {
        for (int i = 0; i < outputs; ++i)
            groups.push_back({i});
    }
    c->offsets.push_back(0);
    for (const auto &group : groups)
    {
        if (group.empty())
        {
            throw std::invalid_argument("empty collision constraint row");
        }
        for (int query : group)
        {
            if (query < 0 || query >= outputs)
            {
                throw std::invalid_argument(
                    "collision constraint query index out of range");
            }
            c->queries.push_back(query);
        }
        c->offsets.push_back(c->queries.size());
    }
    _configuration = c;
    _impl = std::make_unique<Impl>(*c);
}
DeviceCollisionConstraint::DeviceCollisionConstraint(
    std::shared_ptr<const Configuration> c)
    : _configuration(std::move(c)),
      _impl(std::make_unique<Impl>(*_configuration))
{
}
DeviceCollisionConstraint::~DeviceCollisionConstraint() = default;
std::unique_ptr<ilqr::BatchedConstraint> DeviceCollisionConstraint::clone() const
{
    auto out = std::unique_ptr<DeviceCollisionConstraint>(
        new DeviceCollisionConstraint(_configuration));
    out->_threshold = _threshold;
    return out;
}
int DeviceCollisionConstraint::stateSize() const
{
    return _configuration->state_size;
}
int DeviceCollisionConstraint::tangentSize() const
{
    return _configuration->model.nv;
}
int DeviceCollisionConstraint::rows() const
{
    return _configuration->rows();
}
void DeviceCollisionConstraint::setJacobianThreshold(double threshold)
{
    if (std::isnan(threshold))
    {
        throw std::invalid_argument("NaN Jacobian threshold");
    }
    _threshold = threshold;
}
ilqr::Input DeviceCollisionConstraint::values(int node) const
{
    _impl->check(node, false);
    return _impl->values_matrix.col(node);
}
const std::vector<int> &DeviceCollisionConstraint::jacobianRows(int node) const
{
    _impl->check(node, true);
    return _impl->lists[node];
}
ilqr::MatrixInput DeviceCollisionConstraint::jacobian(int node) const
{
    _impl->check(node, true);
    return _impl->jacobians[node].topRows(_impl->lists[node].size());
}
DeviceCollisionStatistics DeviceCollisionConstraint::statistics() const
{
    std::lock_guard lock(_configuration->statistics->mutex);
    return _configuration->statistics->value;
}

void DeviceCollisionConstraint::prepare(ilqr::MatrixInput states,
                                        bool derivatives)
{
    const auto start = Clock::now();
    const auto &c = *_configuration;
    auto &w = *_impl;
    w.ready = false;
    const int n = states.cols(), nq = c.model.nq, nv = c.model.nv,
              ns = c.model.spheres.size(), nj = c.model.joints.size(),
              rows = c.rows();
    if (n < 1 || states.rows() != c.state_size || !states.allFinite())
    {
        throw std::invalid_argument(
            "invalid device collision constraint states");
    }
    for (const auto &joint : c.model.joints)
    {
        if (joint.type == DeviceRobotModel::FreeFlyer ||
            joint.type == DeviceRobotModel::Continuous)
        {
            const int length = joint.type == DeviceRobotModel::FreeFlyer ? 4 : 2;
            const int first = c.offset + joint.q + (length == 4 ? 3 : 0);
            for (int node = 0; node < n; ++node)
            {
                if (std::abs(states.col(node).segment(first, length)
                                 .squaredNorm() - 1.) > 1e-6)
                {
                    throw ilqr::EvaluationError(
                        "device collision requires normalized joint "
                        "configurations");
                }
            }
        }
    }
    w.resize(n, c);
    for (int node = 0; node < n; ++node)
        for (int a = 0; a < nq; ++a)
            w.host_q(node, a) = states(c.offset + a, node);
    Kokkos::deep_copy(w.q, w.host_q);
    Kokkos::deep_copy(w.error, 0);
    runKinematics(w.joints, w.spheres, w.q, w.transforms, w.centers, n, nj, ns);

    const auto joints = w.joints;
    const auto spheres = w.spheres;
    const auto transforms = w.transforms;
    const auto centers = w.centers;
    const auto offsets = w.offsets;
    const auto row_queries = w.queries;
    const auto values = w.values;
    const auto jac = w.jac;
    const auto count = w.count;
    const auto active = w.active;
    const auto error = w.error;
    const Queries queries = w.makeQueries(c);
    const double k = c.sharpness, threshold = _threshold;

    // Row values: smooth minimum of the group's exact clearances.
    Kokkos::parallel_for(
        "collision constraint rows",
        Kokkos::MDRangePolicy<Space, Kokkos::Rank<2>>({0, 0}, {n, rows}),
        KOKKOS_LAMBDA(int node, int row) {
            const int first = offsets(row), last = offsets(row + 1);
            double m = 1e300;
            for (int i = first; i < last; ++i)
            {
                Queries::Result r;
                if (!queries.evaluate(node, row_queries(i), r, true))
                {
                    Kokkos::atomic_exchange(&error(), 1);
                    return;
                }
                m = Kokkos::fmin(m, r.clear);
            }
            double value = m;
            if (last - first > 1)
            {
                double sum = 0.;
                for (int i = first; i < last; ++i)
                {
                    Queries::Result r;
                    queries.evaluate(node, row_queries(i), r, true);
                    sum += Kokkos::exp(-k * (r.clear - m));
                }
                value = m - Kokkos::log(sum) / k;
            }
            values(node, row) = value;
        });

    if (derivatives)
    {
        // Rows at or below the threshold, in increasing order, then their
        // tangent Jacobians: one item per (row, joint), each writing the
        // joint's own columns, so the result is deterministic.
        Kokkos::parallel_for(
            "collision constraint jacobians",
            Kokkos::TeamPolicy<Space>(n, Kokkos::AUTO),
            KOKKOS_LAMBDA(const Team &team) {
                const int node = team.league_rank();
                Kokkos::single(Kokkos::PerTeam(team),
                               [&]()
                               {
                                   int used = 0;
                                   for (int row = 0; row < rows; ++row)
                                   {
                                       if (values(node, row) <= threshold)
                                       {
                                           active(node, used++) = row;
                                       }
                                   }
                                   count(node) = used;
                               });
                team.team_barrier();
                const int used = count(node);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, used * nv),
                                     [&](int item)
                                     {
                                         jac(item / nv, node, item % nv) = 0.;
                                     });
                team.team_barrier();
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, used * (nj - 1)),
                    [&](int item)
                    {
                        const int slot = item / (nj - 1),
                                  joint = 1 + item % (nj - 1);
                        const auto type = joints(joint).type;
                        if (type == DeviceRobotModel::Fixed)
                        {
                            return;
                        }
                        const int row = active(node, slot);
                        const int first = offsets(row), last = offsets(row + 1);
                        // weights of the smooth minimum
                        double m = 1e300;
                        for (int i = first; i < last; ++i)
                        {
                            Queries::Result r;
                            queries.evaluate(node, row_queries(i), r, true);
                            m = Kokkos::fmin(m, r.clear);
                        }
                        double sum = 0.;
                        for (int i = first; i < last; ++i)
                        {
                            Queries::Result r;
                            queries.evaluate(node, row_queries(i), r, true);
                            sum += Kokkos::exp(-k * (r.clear - m));
                        }
                        double cols[6] = {0., 0., 0., 0., 0., 0.};
                        for (int i = first; i < last; ++i)
                        {
                            Queries::Result r;
                            queries.evaluate(node, row_queries(i), r, true);
                            const double weight =
                                last - first > 1
                                ? Kokkos::exp(-k * (r.clear - m)) / sum
                                : 1.;
                            if (weight < 1e-300)
                            {
                                continue;
                            }
                            const double g[3] = {weight * r.g[0],
                                                 weight * r.g[1],
                                                 weight * r.g[2]};
                            jointColumns(joints, transforms, spheres, centers,
                                         node, joint, r.i, g, 1., cols);
                            if (!r.env)
                            {
                                jointColumns(joints, transforms, spheres,
                                             centers, node, joint, r.other, g,
                                             -1., cols);
                            }
                        }
                        const int width =
                            type == DeviceRobotModel::FreeFlyer ? 6 : 1;
                        for (int col = 0; col < width; ++col)
                        {
                            jac(slot, node, joints(joint).v + col) = cols[col];
                        }
                    });
            });
    }

    Kokkos::deep_copy(w.host_values, w.values);
    int failed = 0;
    Kokkos::deep_copy(failed, w.error);
    if (failed)
    {
        throw ilqr::EvaluationError(
            "device collision query failed (out of grid or nonfinite)");
    }
    for (int node = 0; node < n; ++node)
        for (int row = 0; row < rows; ++row)
            w.values_matrix(row, node) = w.host_values(node, row);
    if (!w.values_matrix.allFinite())
    {
        throw ilqr::EvaluationError("nonfinite device collision clearance");
    }
    std::uint64_t download = std::uint64_t(n) * rows * sizeof(double);
    if (derivatives)
    {
        Kokkos::deep_copy(w.host_count, w.count);
        Kokkos::deep_copy(w.host_active, w.active);
        // only the rows used: one strided copy of the leading slots
        int most = 0;
        for (int node = 0; node < n; ++node)
            most = std::max(most, w.host_count(node));
        if (most > 0)
        {
            // slot-major: the leading slots are one contiguous block
            auto used = Kokkos::subview(w.jac, std::make_pair(0, most),
                                        Kokkos::ALL(), Kokkos::ALL());
            auto host_used = Kokkos::subview(
                w.host_jac, std::make_pair(0, most), Kokkos::ALL(),
                Kokkos::ALL());
            Kokkos::deep_copy(host_used, used);
        }
        download += std::uint64_t(n) * (1 + rows + most * nv) * sizeof(int);
        for (int node = 0; node < n; ++node)
        {
            const int used = w.host_count(node);
            auto &list = w.lists[node];
            list.resize(used);
            auto &J = w.jacobians[node];
            for (int slot = 0; slot < used; ++slot)
            {
                list[slot] = w.host_active(node, slot);
                for (int col = 0; col < nv; ++col)
                    J(slot, col) = w.host_jac(slot, node, col);
            }
            if (!J.topRows(used).allFinite())
            {
                throw ilqr::EvaluationError(
                    "nonfinite device collision Jacobian");
            }
        }
    }
    w.derivatives = derivatives;
    w.ready = true;
    std::lock_guard lock(c.statistics->mutex);
    auto &s = c.statistics->value;
    s.value_batches += !derivatives;
    s.derivative_batches += derivatives;
    s.nodes += n;
    s.upload_bytes += std::uint64_t(n) * nq * sizeof(double);
    s.download_bytes += download;
    s.prepare_ms += milliseconds(start);
}
} // namespace horizon::collision
