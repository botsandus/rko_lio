/*
 * MIT License
 *
 * Copyright (c) 2025 Meher V.R. Malladi.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "base_node.hpp"
#include "rko_lio/ros/utils/point_cloud_read.hpp"
#include "rko_lio/ros/utils/time.hpp"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <rclcpp_components/register_node_macro.hpp>
#include <set>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace rko_lio::ros {
namespace {
class OnlineNode : public BaseNode {
  const double max_stamp_offset_s = node->declare_parameter<double>("max_stamp_offset_s", 0.0);

  std::set<std::string> dropping;

  // Check each subscription before a bad stamp can advance the merge or the newest IMU time.
  bool accept_stamp(const builtin_interfaces::msg::Time& stamp, const std::string& topic) {
    if (max_stamp_offset_s == 0.0) {
      return true;
    }
    const auto time = std::chrono::seconds(stamp.sec) + std::chrono::nanoseconds(stamp.nanosec);
    const double offset = core::to_seconds(time - utils::to_ns(node->now()));
    const bool drop = std::abs(offset) > max_stamp_offset_s;
    if (drop && dropping.insert(topic).second) {
      spdlog::warn("Dropping messages from {}: stamp {:+.3f} s from the node clock, limit {} s.", topic, offset,
                   max_stamp_offset_s);
    } else if (!drop && dropping.erase(topic) != 0) {
      spdlog::info("Accepting messages from {} again: stamp {:+.3f} s from the node clock.", topic, offset);
    }
    return !drop;
  }

public:
  std::vector<rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr> imu_subs;
  rclcpp::SubscriptionBase::SharedPtr lidar_sub;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> multi_lidar_subs;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_odom_sub;

  explicit OnlineNode(const rclcpp::NodeOptions& options)
      : BaseNode("rko_lio_online_node", options, /*wait_for_every_imu=*/false) {
    if (!std::isfinite(max_stamp_offset_s) || max_stamp_offset_s < 0.0) {
      throw std::invalid_argument("max_stamp_offset_s must be finite and non-negative");
    }
    const auto qos_imu = rclcpp::SensorDataQoS().keep_last(100);
    const auto qos_lidar = rclcpp::SensorDataQoS().keep_last(10);

    for (std::size_t input = 0; input < imu_inputs.size(); ++input) {
      imu_subs.push_back(node->create_subscription<sensor_msgs::msg::Imu>(
          imu_inputs[input].topic, qos_imu, [this, input](const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg) {
            if (accept_stamp(imu_msg->header.stamp, imu_inputs[input].topic)) {
              imu_callback(imu_msg, input);
            }
          }));
    }

    if (lidar_topics.empty()) {
      lidar_sub = utils::create_lidar_subscription(
          node, lidar_topic, qos_lidar, [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) {
            if (accept_stamp(lidar_msg->header.stamp, lidar_topic)) {
              lidar_callback(lidar_msg);
            }
          });
    }
    for (std::size_t input = 0; input < lidar_topics.size(); ++input) {
      multi_lidar_subs.push_back(utils::create_lidar_subscription(
          node, lidar_topics[input], qos_lidar,
          [this, input](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg) {
            if (accept_stamp(lidar_msg->header.stamp, lidar_topics[input])) {
              multi_lidar_callback(lidar_msg, input);
            }
          }));
    }
    if (wheel_odom_fallback) {
      wheel_odom_sub = node->create_subscription<nav_msgs::msg::Odometry>(
          wheel_odom_topic, rclcpp::SensorDataQoS(), [this](const nav_msgs::msg::Odometry::ConstSharedPtr& odom_msg) {
            if (accept_stamp(odom_msg->header.stamp, wheel_odom_topic)) {
              wheel_odom_callback(odom_msg);
            }
          });
    }
  }

  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr get_node_base_interface() const {
    return node->get_node_base_interface();
  }
};
} // namespace
} // namespace rko_lio::ros

RCLCPP_COMPONENTS_REGISTER_NODE(rko_lio::ros::OnlineNode)
