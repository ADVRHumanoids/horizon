#pragma once
/** Online generation of pose references (e.g. a tool target following a
 * gizmo, a teleoperation device or waypoints) with bounded speed and
 * acceleration, linear and angular.
 *
 * The generator moves a reference pose towards a goal that may change at
 * every tick. Each tick it chooses the fastest velocity from which it can
 * still stop on the goal with the acceleration limit (the discrete braking
 * curve: from speed (j + r) a dt, j integer and r in [0, 1), braking by
 * a dt per tick moves a dt^2 (j (j + 1) / 2 + (j + 1) r) before landing),
 * moves its velocity towards it by at most a dt, then integrates. It lands
 * on a static goal exactly, without overshoot or chatter. A moving goal is
 * chased as if it would stop: at speed v it trails by about v^2 / (2 a). Orientation follows the same law on the rotation vector
 * log(R_goal R^T) (world frame): the shortest rotation.
 *
 * Quaternions are (x, y, z, w), as in framePose.
 */
#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace horizon::reference
{

struct Limits
{
    double speed = .3;                // [m/s]
    double acceleration = .5;         // [m/s^2]
    double angular_speed = 1.;        // [rad/s]
    double angular_acceleration = 2.; // [rad/s^2]
};

struct PoseState
{
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero(); // world frame
};

class PoseGenerator
{
  public:
    PoseGenerator(const Limits &limits, double dt);

    /** Place the reference at a pose, at rest. */
    void reset(const Eigen::Vector3d &position,
               const Eigen::Quaterniond &orientation);
    const PoseState &state() const { return _state; }
    const Limits &limits() const { return _limits; }
    void setLimits(const Limits &limits);
    double dt() const { return _dt; }

    /** Advance one tick towards the goal. */
    const PoseState &step(const Eigen::Vector3d &goal_position,
                          const Eigen::Quaterniond &goal_orientation);

    /** The reference over nodes + 1 ticks if the goal stays put: column 0
     * is the current state, column 1 what step() returns next. The state
     * does not change. Quaternions as (x, y, z, w) columns. */
    void preview(const Eigen::Vector3d &goal_position,
                 const Eigen::Quaterniond &goal_orientation, int nodes,
                 Eigen::Matrix3Xd &positions,
                 Eigen::Matrix4Xd &quaternions) const;

    /** The same along a goal sequence: tick k + 1 moves towards goal column
     * k (e.g. a moving target sampled over the horizon). */
    void preview(const Eigen::Matrix3Xd &goal_positions,
                 const Eigen::Matrix4Xd &goal_quaternions,
                 Eigen::Matrix3Xd &positions,
                 Eigen::Matrix4Xd &quaternions) const;

    /** The speed from which braking at `acceleration` per tick stops within
     * `distance`: the discrete braking curve. */
    static double brakingSpeed(double distance, double acceleration,
                               double dt);

  private:
    static void advance(PoseState &state, const Eigen::Vector3d &goal_position,
                        const Eigen::Quaterniond &goal_orientation,
                        const Limits &limits, double dt);
    Limits _limits;
    double _dt;
    PoseState _state;
};

/** Goal conditioning: the closest point of a ball or of a box.
 * Anti-windup: clamp the goal into a ball around the actual tool position
 * (clampToBall(goal, tool, max_lag)) and its orientation within an angle of
 * the actual one (clampRotation): the reference stops chasing a goal the
 * robot cannot reach, and still moves within its limits. */
Eigen::Vector3d clampToBall(const Eigen::Vector3d &point,
                            const Eigen::Vector3d &center, double radius);
Eigen::Vector3d clampToBox(const Eigen::Vector3d &point,
                           const Eigen::Vector3d &lower,
                           const Eigen::Vector3d &upper);

/** The rotation closest to `goal` within `max_angle` of `center`, along
 * the shortest rotation between them. */
Eigen::Quaterniond clampRotation(const Eigen::Quaterniond &goal,
                                 const Eigen::Quaterniond &center,
                                 double max_angle);

/** Rotation vector of q (world frame), angle in [0, pi]. */
Eigen::Vector3d rotationVector(const Eigen::Quaterniond &q);

} // namespace horizon::reference
