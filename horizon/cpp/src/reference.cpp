#include "horizon/reference.h"

#include <cmath>
#include <stdexcept>

namespace horizon::reference
{
namespace
{
void checkLimits(const Limits &l)
{
    for (double value : {l.speed, l.acceleration, l.angular_speed,
                         l.angular_acceleration})
    {
        if (!(std::isfinite(value) && value > 0))
        {
            throw std::invalid_argument(
                "reference limits must be finite and positive");
        }
    }
}

/** One tick of the bounded-acceleration law on a vector distance `gap`
 * (goal minus reference): returns the new velocity; sets `land` when the
 * goal is reached within this tick and the motion can stop there. */
Eigen::Vector3d limitedVelocity(const Eigen::Vector3d &gap,
                                const Eigen::Vector3d &velocity, double speed,
                                double acceleration, double dt, bool &land)
{
    const double change = acceleration * dt;
    // Land exactly: the velocity that reaches the goal this tick is
    // reachable, and stopping from it next tick is too.
    const Eigen::Vector3d landing = gap / dt;
    land = landing.norm() <= change && (landing - velocity).norm() <= change;
    if (land)
    {
        return landing;
    }
    const double distance = gap.norm();
    const double cruise = std::min(
        speed, PoseGenerator::brakingSpeed(distance, acceleration, dt));
    const Eigen::Vector3d desired =
        distance > 0 ? Eigen::Vector3d(gap * (cruise / distance))
                     : Eigen::Vector3d::Zero();
    Eigen::Vector3d delta = desired - velocity;
    const double norm = delta.norm();
    if (norm > change)
    {
        delta *= change / norm;
    }
    return velocity + delta;
}

Eigen::Quaterniond exponential(const Eigen::Vector3d &w)
{
    const double angle = w.norm();
    if (angle < 1e-12)
    {
        return Eigen::Quaterniond(1., .5 * w.x(), .5 * w.y(), .5 * w.z())
            .normalized();
    }
    return Eigen::Quaterniond(Eigen::AngleAxisd(angle, w / angle));
}
} // namespace

Eigen::Vector3d rotationVector(const Eigen::Quaterniond &q)
{
    Eigen::Quaterniond p = q.normalized();
    if (p.w() < 0)
    {
        p.coeffs() *= -1; // the shortest rotation
    }
    const double s = p.vec().norm();
    if (s < 1e-12)
    {
        return 2. * p.vec();
    }
    return 2. * std::atan2(s, p.w()) * p.vec() / s;
}

double PoseGenerator::brakingSpeed(double distance, double acceleration,
                                   double dt)
{
    // Braking from (j + r) a dt (integer j, r in [0, 1)) moves
    // (j + r), (j - 1 + r), ..., r times a dt^2, the last move landing:
    // x = d / (a dt^2) = j (j + 1) / 2 + (j + 1) r. Each tick lowers j by
    // one and keeps r, so the motion lands exactly.
    const double x = std::max(distance, 0.) / (acceleration * dt * dt);
    double j = std::floor(.5 * (std::sqrt(1. + 8. * x) - 1.));
    while ((j + 1) * (j + 2) / 2 <= x)
    {
        ++j; // rounding
    }
    while (j > 0 && j * (j + 1) / 2 > x)
    {
        --j;
    }
    const double r = (x - j * (j + 1) / 2) / (j + 1);
    return (j + r) * acceleration * dt;
}

PoseGenerator::PoseGenerator(const Limits &limits, double dt)
    : _limits(limits), _dt(dt)
{
    checkLimits(limits);
    if (!(std::isfinite(dt) && dt > 0))
    {
        throw std::invalid_argument("reference dt must be positive");
    }
}

void PoseGenerator::setLimits(const Limits &limits)
{
    checkLimits(limits);
    _limits = limits;
}

void PoseGenerator::reset(const Eigen::Vector3d &position,
                          const Eigen::Quaterniond &orientation)
{
    _state = PoseState{};
    _state.position = position;
    _state.orientation = orientation.normalized();
}

void PoseGenerator::advance(PoseState &s, const Eigen::Vector3d &goal_position,
                            const Eigen::Quaterniond &goal_orientation,
                            const Limits &l, double dt)
{
    bool land = false;
    s.velocity = limitedVelocity(goal_position - s.position, s.velocity,
                                 l.speed, l.acceleration, dt, land);
    if (land)
    {
        s.position = goal_position;
        s.velocity.setZero();
    }
    else
    {
        s.position += dt * s.velocity;
    }

    const Eigen::Quaterniond goal = goal_orientation.normalized();
    const Eigen::Vector3d error = rotationVector(goal * s.orientation.conjugate());
    s.angular_velocity =
        limitedVelocity(error, s.angular_velocity, l.angular_speed,
                        l.angular_acceleration, dt, land);
    if (land)
    {
        s.orientation = goal;
        s.angular_velocity.setZero();
    }
    else
    {
        s.orientation =
            (exponential(dt * s.angular_velocity) * s.orientation).normalized();
    }
}

const PoseState &PoseGenerator::step(const Eigen::Vector3d &goal_position,
                                     const Eigen::Quaterniond &goal_orientation)
{
    advance(_state, goal_position, goal_orientation, _limits, _dt);
    return _state;
}

void PoseGenerator::preview(const Eigen::Vector3d &goal_position,
                            const Eigen::Quaterniond &goal_orientation,
                            int nodes, Eigen::Matrix3Xd &positions,
                            Eigen::Matrix4Xd &quaternions) const
{
    if (nodes < 0)
    {
        throw std::invalid_argument("preview needs nodes >= 0");
    }
    positions.resize(3, nodes + 1);
    quaternions.resize(4, nodes + 1);
    PoseState s = _state;
    for (int k = 0; k <= nodes; ++k)
    {
        if (k > 0)
        {
            advance(s, goal_position, goal_orientation, _limits, _dt);
        }
        positions.col(k) = s.position;
        quaternions.col(k) = s.orientation.coeffs(); // (x, y, z, w)
    }
}

void PoseGenerator::preview(const Eigen::Matrix3Xd &goal_positions,
                            const Eigen::Matrix4Xd &goal_quaternions,
                            Eigen::Matrix3Xd &positions,
                            Eigen::Matrix4Xd &quaternions) const
{
    if (goal_quaternions.cols() != goal_positions.cols())
    {
        throw std::invalid_argument("preview needs as many goal quaternions as positions");
    }
    const Eigen::Index nodes = goal_positions.cols();
    positions.resize(3, nodes + 1);
    quaternions.resize(4, nodes + 1);
    PoseState s = _state;
    positions.col(0) = s.position;
    quaternions.col(0) = s.orientation.coeffs();
    for (Eigen::Index k = 0; k < nodes; ++k)
    {
        const Eigen::Vector4d c = goal_quaternions.col(k);
        advance(s, goal_positions.col(k), Eigen::Quaterniond(c[3], c[0], c[1], c[2]),
                _limits, _dt);
        positions.col(k + 1) = s.position;
        quaternions.col(k + 1) = s.orientation.coeffs();
    }
}

Eigen::Vector3d clampToBall(const Eigen::Vector3d &point,
                            const Eigen::Vector3d &center, double radius)
{
    const Eigen::Vector3d offset = point - center;
    const double distance = offset.norm();
    return distance <= radius ? point
                              : Eigen::Vector3d(center + offset * (radius / distance));
}

Eigen::Quaterniond clampRotation(const Eigen::Quaterniond &goal,
                                 const Eigen::Quaterniond &center,
                                 double max_angle)
{
    const Eigen::Quaterniond c = center.normalized();
    const Eigen::Vector3d error = rotationVector(goal.normalized() * c.conjugate());
    const double angle = error.norm();
    if (angle <= max_angle)
    {
        return goal.normalized();
    }
    return (exponential(error * (max_angle / angle)) * c).normalized();
}

Eigen::Vector3d clampToBox(const Eigen::Vector3d &point,
                           const Eigen::Vector3d &lower,
                           const Eigen::Vector3d &upper)
{
    return point.cwiseMax(lower).cwiseMin(upper);
}

} // namespace horizon::reference
