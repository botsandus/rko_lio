#include "../core/eigen_approx.hpp"
#include "../core/synthetic_clouds.hpp"
#include "latched_count.hpp"
#include "rko_lio/ros/base_node.hpp"
#include "rko_lio/ros/utils/time.hpp"
#include "rko_lio/ros/utils/transforms.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <iterator>
#include <memory>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace std::chrono_literals;
using rko_lio::core::Nsec;
using rko_lio::core::Vector3sVector;
using rko_lio::ros::BaseNode;
using rko_lio::tests::approx_equal;
using rko_lio::tests::make_hollow_cube;

void set_tf(
    BaseNode& lio, const std::string& parent, const std::string& child, const Nsec time, const Sophus::SE3s& T) {
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = rko_lio::ros::utils::to_ros_time(time);
  transform.header.frame_id = parent;
  transform.child_frame_id = child;
  transform.transform = rko_lio::ros::utils::sophus_to_transform(T);
  lio.tf_buffer->setTransform(transform, "test");
}

// The room as seen from room_T_lidar, and whether its payload is registered within 5 s.
bool registers(BaseNode& lio, const Sophus::SE3s& room_T_lidar, const Nsec time) {
  Vector3sVector cloud;
  std::ranges::transform(make_hollow_cube(), std::back_inserter(cloud),
                         [&](const Eigen::Vector3s& p) { return room_T_lidar.inverse() * p; });
  lio.add_to_lidar_buffer(
      {.timestamps = {{.min = time, .max = time, .per_point = {}}}, .clouds = {cloud}, .lidar2base = {Sophus::SE3s{}}});
  for (const auto deadline = std::chrono::steady_clock::now() + 5s; std::chrono::steady_clock::now() < deadline;
       std::this_thread::sleep_for(1ms)) {
    const std::scoped_lock lock(lio.buffer_mutex, lio.local_map_mutex);
    if (lio.lidar_buffer.empty() && !lio.registration_busy) {
      return lio.lio->lidar_state.time == time;
    }
  }
  return false;
}
} // namespace

TEST_CASE("guess_frame: the odometry follows a lidar on a moving mast without an IMU", "[guess_frame]") {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  rclcpp::NodeOptions options;
  options.parameter_overrides({{"guess_frame", "odom"},
                               {"lidar_topic", "/lidar"},
                               {"base_frame", "lidar"},
                               {"deskew", false},
                               {"voxel_size", 0.4}, // under the cube's point spacing, so the map holds every point
                               {"publish_odom", false},
                               {"publish_odom_tf", false}});
  BaseNode lio("guess_frame_test", options, false);

  const auto pose = [&] {
    const std::scoped_lock lock(lio.local_map_mutex);
    return lio.lio->lidar_state.pose;
  };
  const auto move_to = [&](const Nsec time, const float x, const float height) {
    const Sophus::SE3s odom_T_base = Sophus::SE3s::transX(x);
    const Sophus::SE3s base_T_lidar(Sophus::SO3s::rotZ(2.1F), Eigen::Vector3s(0, 0, height));
    set_tf(lio, "odom", "base", time, odom_T_base);
    set_tf(lio, "base", "lidar", time, base_T_lidar);
    return odom_T_base * base_T_lidar;
  };

  // it starts at the lidar's pose in the guess frame
  const Sophus::SE3s start = move_to(10s, 1.0F, 0.5F);
  REQUIRE(registers(lio, start, 10s));
  REQUIRE(approx_equal(pose(), start, 1e-5));

  // the mast rises farther than the correspondence distance while the base drives
  const Sophus::SE3s raised = move_to(10s + 100ms, 1.2F, 1.4F);
  REQUIRE(registers(lio, raised, 10s + 100ms));
  REQUIRE(approx_equal(pose(), raised, 1e-2));

  // tf has not reached this payload: it is dropped, and the next one registers from the last pose
  REQUIRE_FALSE(registers(lio, raised, 10s + 200ms));
  const Sophus::SE3s lowered = move_to(10s + 300ms, 1.4F, 0.5F);
  REQUIRE(registers(lio, lowered, 10s + 300ms));
  REQUIRE(approx_equal(pose(), lowered, 1e-2));
}

TEST_CASE("guess_frame: refuses to give base_frame a second tf parent and to bridge payload gaps", "[guess_frame]") {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  const bool second_parent = GENERATE(true, false);
  rclcpp::NodeOptions options;
  options.parameter_overrides({{"guess_frame", "odom"},
                               {"lidar_topic", "/lidar"},
                               {"base_frame", "lidar"},
                               {"odom_frame", "odom_lidar"},
                               {"publish_odom_tf", second_parent},
                               {"bridge_payload_gaps", !second_parent}});
  REQUIRE_THROWS_AS(BaseNode("guess_frame_test", options, false), std::invalid_argument);
}

TEST_CASE("wheel_odom_fallback: the odometry goes on through an IMU dropout", "[wheel_odom_fallback]") {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  rclcpp::NodeOptions options;
  options.parameter_overrides({{"imu_topic", "/imu"},
                               {"lidar_topic", "/lidar"},
                               {"wheel_odom_fallback", true},
                               {"wheel_odom_topic", "/wheels"},
                               {"base_frame", "base"},
                               {"deskew", false},
                               {"voxel_size", 0.4}, // under the cube's point spacing, so the map holds every point
                               {"publish_odom", false},
                               {"publish_odom_tf", false}});
  BaseNode lio("wheel_odom_fallback_test", options, false);
  set_tf(lio, "base", "imu", 10s, Sophus::SE3s{});
  rko_lio::tests::LatchedCount imu_count(lio.imu_count_publisher->get_topic_name());

  const auto pose = [&] {
    const std::scoped_lock lock(lio.local_map_mutex);
    return lio.lio->lidar_state.pose;
  };
  const auto imu_at_rest = [&](const Nsec time) {
    const auto msg = std::make_shared<sensor_msgs::msg::Imu>();
    msg->header.stamp = rko_lio::ros::utils::to_ros_time(time);
    msg->header.frame_id = "imu";
    msg->linear_acceleration.z = 9.81;
    lio.imu_callback(msg, 0);
  };
  const auto wheels = [&](const Nsec time, const double x) {
    const auto msg = std::make_shared<nav_msgs::msg::Odometry>();
    msg->header.stamp = rko_lio::ros::utils::to_ros_time(time);
    msg->header.frame_id = "odom";
    msg->child_frame_id = "base";
    msg->pose.pose.position.x = x;
    lio.wheel_odom_callback(msg);
  };

  // the odometry starts at its own origin, wherever the wheels are
  wheels(10s, 3.0);
  imu_at_rest(10s + 50ms);
  REQUIRE(registers(lio, Sophus::SE3s{}, 10s));
  REQUIRE(approx_equal(pose(), Sophus::SE3s{}, 1e-5));

  // The IMU is silent. Each payload moves farther than the correspondence distance, so ICP reaches it only from the
  // wheel odometry.
  wheels(10s + 300ms, 3.9);
  wheels(10s + 350ms, 3.9);
  REQUIRE(registers(lio, Sophus::SE3s::transX(0.9F), 10s + 300ms));
  REQUIRE(approx_equal(pose(), Sophus::SE3s::transX(0.9F), 1e-2));
  REQUIRE(imu_count.becomes(0));

  // one IMU sample is not enough
  wheels(10s + 600ms, 3.0);
  wheels(10s + 650ms, 3.0);
  imu_at_rest(10s + 500ms);
  imu_at_rest(10s + 650ms);
  REQUIRE(registers(lio, Sophus::SE3s{}, 10s + 600ms));
  REQUIRE(approx_equal(pose(), Sophus::SE3s{}, 1e-2));

  // two are: the robot keeps the last payload's velocity, as the IMU has it, while the wheels slip
  wheels(10s + 900ms, 8.0);
  wheels(10s + 950ms, 8.0);
  imu_at_rest(10s + 800ms);
  imu_at_rest(10s + 950ms);
  REQUIRE(registers(lio, Sophus::SE3s::transX(-0.9F), 10s + 900ms));
  REQUIRE(approx_equal(pose(), Sophus::SE3s::transX(-0.9F), 1e-2));
  REQUIRE(imu_count.becomes(1));
}

TEST_CASE("wheel_odom_fallback: refuses to run without a wheel odometry topic", "[wheel_odom_fallback]") {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  rclcpp::NodeOptions options;
  options.parameter_overrides(
      {{"imu_topic", "/imu"}, {"lidar_topic", "/lidar"}, {"base_frame", "base"}, {"wheel_odom_fallback", true}});
  REQUIRE_THROWS_AS(BaseNode("wheel_odom_fallback_test", options, false), std::invalid_argument);
}
