#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <string>

namespace rko_lio::tests {
// A subscription to a latched count.
struct LatchedCount {
  std::optional<std::uint32_t> latest;
  rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared("latched_count_test");
  rclcpp::Subscription<std_msgs::msg::UInt32>::SharedPtr subscription;
  rclcpp::executors::SingleThreadedExecutor executor;

  explicit LatchedCount(const std::string& topic)
      : subscription(node->create_subscription<std_msgs::msg::UInt32>(
            topic, rclcpp::QoS(1).transient_local(), [this](const std_msgs::msg::UInt32& count) {
              latest = count.data;
            })) {
    executor.add_node(node);
  }

  // whether count arrives within 10 s
  bool becomes(const std::uint32_t count) {
    using namespace std::chrono_literals;
    for (const auto deadline = std::chrono::steady_clock::now() + 10s;
         latest != count && std::chrono::steady_clock::now() < deadline;) {
      executor.spin_once(10ms);
    }
    return latest == count;
  }
};
} // namespace rko_lio::tests
