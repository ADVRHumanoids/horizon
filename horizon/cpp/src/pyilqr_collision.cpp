#include "horizon/collision.h"
#ifdef HORIZON_WITH_OPENVDB
#include "horizon/openvdb_collision.h"
#endif
#if defined(HORIZON_WITH_KOKKOS) && defined(HORIZON_WITH_PINOCCHIO)
#include "horizon/device_collision.h"
#include "horizon/kokkos_runtime.h"
#endif
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace horizon::collision;
void bindIlqrCollision(py::module_ &m)
{
#if defined(HORIZON_WITH_KOKKOS) && defined(HORIZON_WITH_PINOCCHIO)
    py::class_<KokkosRuntime>(m, "KokkosRuntime",
                              "Owns the Kokkos runtime. Use as a context manager:\n"
                              "with KokkosRuntime(): ... finalizes Kokkos on exit,\n"
                              "after collecting unreachable solvers and costs.")
        .def(py::init<>())
        .def("release", &KokkosRuntime::release)
        .def("__enter__", [](KokkosRuntime &self) -> KokkosRuntime & { return self; },
             py::return_value_policy::reference)
        .def("__exit__",
             [](KokkosRuntime &self, py::args)
             {
                 py::module_::import("gc").attr("collect")();
                 self.release();
                 return false;
             });
    py::class_<DeviceCollisionCost, std::shared_ptr<DeviceCollisionCost>>(
        m, "DeviceCollisionCost")
        .def_static("execution_space", &DeviceCollisionCost::executionSpace)
        .def("batch_counts",
             [](const DeviceCollisionCost &cost)
             {
                 auto stats = cost.statistics();
                 return py::make_tuple(stats.value_batches,
                                       stats.derivative_batches);
             })
        .def("tangent_size", &DeviceCollisionCost::tangentSize)
        .def("state_size", &DeviceCollisionCost::stateSize)
        // Evaluate the cost outside iLQR (e.g. to give another solver the
        // same function): states holds one column per node. Returns the
        // per-node values and, with derivatives, the tangent gradients
        // (one column per node) and the Gauss-Newton Hessians packed by
        // rows of their upper triangle.
        .def(
            "evaluate",
            [](DeviceCollisionCost &cost, const Eigen::MatrixXd &states,
               bool derivatives)
            {
                cost.prepare(states, derivatives);
                const int n = states.cols(), nv = cost.tangentSize();
                Eigen::VectorXd values(n);
                for (int k = 0; k < n; ++k)
                {
                    values[k] = cost.value(k);
                }
                if (!derivatives)
                {
                    return py::make_tuple(values);
                }
                Eigen::MatrixXd gradients(nv, n),
                    hessians(nv * (nv + 1) / 2, n);
                for (int k = 0; k < n; ++k)
                {
                    gradients.col(k) = cost.gradient(k);
                    hessians.col(k) = cost.packedHessian(k);
                }
                return py::make_tuple(values, gradients, hessians);
            },
            py::arg("states"), py::arg("derivatives") = true)
        // Collision step control, as iLQR uses it: (alpha, node, item) for
        // tangent `directions` (one column per node), then the trial check.
        .def(
            "step_limit",
            [](DeviceCollisionCost &cost, const Eigen::MatrixXd &states,
               const Eigen::MatrixXd &directions, double tau, double allowance)
            {
                const auto limit =
                    cost.stepLimit(states, directions, tau, allowance);
                return py::make_tuple(limit.alpha, limit.node, limit.query);
            },
            py::arg("states"), py::arg("directions"), py::arg("tau") = .9,
            py::arg("allowance") = .005)
        .def("step_admissible", &DeviceCollisionCost::stepAdmissible,
             py::arg("states"), py::arg("tau") = .9,
             py::arg("allowance") = .005)
        .def("distances", &DeviceCollisionCost::distances, py::arg("states"));
    py::class_<DeviceCollisionConstraint,
               std::shared_ptr<DeviceCollisionConstraint>>(
        m, "DeviceCollisionConstraint")
        .def_property_readonly("rows", &DeviceCollisionConstraint::rows)
        .def("tangent_size", &DeviceCollisionConstraint::tangentSize)
        .def("set_jacobian_threshold",
             &DeviceCollisionConstraint::setJacobianThreshold)
        .def("prepare_ms",
             [](const DeviceCollisionConstraint &c)
             { return c.statistics().prepare_ms; })
        // Values (rows x nodes) and, with derivatives, per node the rows
        // with a Jacobian and their Jacobians.
        .def(
            "evaluate",
            [](DeviceCollisionConstraint &c, const Eigen::MatrixXd &states,
               bool derivatives)
            {
                c.prepare(states, derivatives);
                const int n = states.cols();
                Eigen::MatrixXd values(c.rows(), n);
                for (int k = 0; k < n; ++k)
                {
                    values.col(k) = c.values(k);
                }
                if (!derivatives)
                {
                    return py::make_tuple(values);
                }
                py::list rows, jacobians;
                for (int k = 0; k < n; ++k)
                {
                    rows.append(c.jacobianRows(k));
                    jacobians.append(Eigen::MatrixXd(c.jacobian(k)));
                }
                return py::make_tuple(values, rows, jacobians);
            },
            py::arg("states"), py::arg("derivatives") = true);
#endif
    py::class_<DistanceField, std::shared_ptr<DistanceField>>(m,
                                                              "DistanceField")
        .def("query",
             [](const DistanceField &field, const Eigen::Vector3d &p)
             {
                 auto s = field.query(p);
                 return py::make_tuple(s.distance, s.gradient);
             });
    py::class_<SdfGrid, DistanceField, std::shared_ptr<SdfGrid>>(m, "SdfGrid")
        .def(
            py::init(
                [](Eigen::Vector3i dims, Eigen::Vector3d origin, double voxel,
                   py::array_t<float, py::array::c_style | py::array::forcecast>
                       values)
                {
                    return std::make_shared<SdfGrid>(
                        dims, origin, voxel,
                        std::vector<float>(values.data(),
                                           values.data() + values.size()));
                }),
            py::arg("dimensions"), py::arg("origin"), py::arg("voxel_size"),
            py::arg("values"))
        .def_property_readonly("dimensions", &SdfGrid::dimensions)
        .def_property_readonly("origin", &SdfGrid::origin)
        .def_property_readonly("voxel_size", &SdfGrid::voxelSize);
#ifdef HORIZON_WITH_OPENVDB
    py::class_<OpenVdbDistanceField, DistanceField,
               std::shared_ptr<OpenVdbDistanceField>>(m, "OpenVdbDistanceField")
        .def(py::init<const std::string &>());
#endif
    py::class_<SphereField, DistanceField, std::shared_ptr<SphereField>>(
        m, "SphereField")
        .def(py::init<Eigen::Vector3d, double>());
    py::class_<PlaneField, DistanceField, std::shared_ptr<PlaneField>>(
        m, "PlaneField")
        .def(py::init<Eigen::Vector3d, Eigen::Vector3d>());
}
