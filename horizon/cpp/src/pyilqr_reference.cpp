#include "horizon/reference.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace horizon::reference;

namespace
{
// Quaternions cross the binding as (x, y, z, w) vectors, as in framePose.
Eigen::Quaterniond quaternion(const Eigen::Vector4d &xyzw)
{
    if (!(xyzw.allFinite() && xyzw.norm() > 1e-9))
    {
        throw std::invalid_argument("quaternion must be finite and nonzero (x, y, z, w)");
    }
    return Eigen::Quaterniond(xyzw[3], xyzw[0], xyzw[1], xyzw[2]).normalized();
}

Eigen::Vector4d coefficients(const Eigen::Quaterniond &q)
{
    return q.coeffs(); // Eigen stores (x, y, z, w)
}
} // namespace

void bindReference(py::module_ &m)
{
    py::class_<Limits>(m, "ReferenceLimits",
                       "Speed and acceleration limits, linear [m/s, m/s^2] and angular [rad/s, rad/s^2].")
        .def(py::init(
                 [](double speed, double acceleration, double angular_speed,
                    double angular_acceleration)
                 {
                     return Limits{speed, acceleration, angular_speed,
                                   angular_acceleration};
                 }),
             py::arg("speed") = .3, py::arg("acceleration") = .5,
             py::arg("angular_speed") = 1., py::arg("angular_acceleration") = 2.)
        .def_readwrite("speed", &Limits::speed)
        .def_readwrite("acceleration", &Limits::acceleration)
        .def_readwrite("angular_speed", &Limits::angular_speed)
        .def_readwrite("angular_acceleration", &Limits::angular_acceleration)
        .def("__repr__", [](const Limits &l)
             { return "ReferenceLimits(speed=" + std::to_string(l.speed) +
                      ", acceleration=" + std::to_string(l.acceleration) +
                      ", angular_speed=" + std::to_string(l.angular_speed) +
                      ", angular_acceleration=" + std::to_string(l.angular_acceleration) + ")"; });

    py::class_<PoseGenerator>(
        m, "PoseReference",
        "Pose reference moving towards a goal with bounded speed and acceleration "
        "(horizon/reference.h). Quaternions are (x, y, z, w).")
        .def(py::init<const Limits &, double>(), py::arg("limits"), py::arg("dt"))
        .def("reset",
             [](PoseGenerator &g, const Eigen::Vector3d &p, const Eigen::Vector4d &q)
             { g.reset(p, quaternion(q)); },
             py::arg("position"), py::arg("quaternion") = Eigen::Vector4d(0, 0, 0, 1))
        .def("step",
             [](PoseGenerator &g, const Eigen::Vector3d &p, const Eigen::Vector4d &q)
             {
                 const auto &s = g.step(p, quaternion(q));
                 return py::make_tuple(Eigen::Vector3d(s.position), coefficients(s.orientation));
             },
             py::arg("goal_position"), py::arg("goal_quaternion") = Eigen::Vector4d(0, 0, 0, 1),
             "Advance one tick; returns (position, quaternion).")
        .def("preview",
             [](const PoseGenerator &g, const Eigen::Vector3d &p, const Eigen::Vector4d &q,
                int nodes)
             {
                 Eigen::Matrix3Xd positions;
                 Eigen::Matrix4Xd quaternions;
                 g.preview(p, quaternion(q), nodes, positions, quaternions);
                 return py::make_tuple(positions, quaternions);
             },
             py::arg("goal_position"), py::arg("goal_quaternion") = Eigen::Vector4d(0, 0, 0, 1),
             py::arg("nodes"),
             "(3 x nodes+1, 4 x nodes+1) if the goal stays put: column 0 is the current "
             "state, column 1 the next step. The state does not change.")
        .def("preview_along",
             [](const PoseGenerator &g, const Eigen::Matrix3Xd &positions,
                const Eigen::Matrix4Xd &quaternions)
             {
                 Eigen::Matrix3Xd p;
                 Eigen::Matrix4Xd q;
                 g.preview(positions, quaternions, p, q);
                 return py::make_tuple(p, q);
             },
             py::arg("goal_positions"), py::arg("goal_quaternions"),
             "Preview along a goal sequence (3 x N, 4 x N): column k + 1 moves towards goal k.")
        .def_property("limits", &PoseGenerator::limits, &PoseGenerator::setLimits)
        .def_property_readonly("dt", &PoseGenerator::dt)
        .def_property_readonly("position", [](const PoseGenerator &g)
                               { return Eigen::Vector3d(g.state().position); })
        .def_property_readonly("velocity", [](const PoseGenerator &g)
                               { return Eigen::Vector3d(g.state().velocity); })
        .def_property_readonly("quaternion", [](const PoseGenerator &g)
                               { return coefficients(g.state().orientation); })
        .def_property_readonly("angular_velocity", [](const PoseGenerator &g)
                               { return Eigen::Vector3d(g.state().angular_velocity); });

    m.def("clampToBall", &clampToBall, py::arg("point"), py::arg("center"), py::arg("radius"));
    m.def("clampRotation",
          [](const Eigen::Vector4d &goal, const Eigen::Vector4d &center, double max_angle)
          { return coefficients(clampRotation(quaternion(goal), quaternion(center), max_angle)); },
          py::arg("goal"), py::arg("center"), py::arg("max_angle"),
          "Quaternion (x, y, z, w) closest to goal within max_angle of center.");
    m.def("clampToBox", &clampToBox, py::arg("point"), py::arg("lower"), py::arg("upper"));
}
