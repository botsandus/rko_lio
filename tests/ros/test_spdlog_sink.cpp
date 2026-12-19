#include "rko_lio/ros/utils/spdlog_sink.hpp"
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <format>
#include <memory>
#include <rclcpp/logger.hpp>
#include <rcutils/logging.h>
#include <spdlog/spdlog.h>
#include <string>
#include <vector>

namespace {
using namespace std::chrono_literals;
using rko_lio::ros::utils::RclcppSink;

constexpr spdlog::log_clock::time_point START{};
constexpr auto LIDAR_PERIOD = 100ms;

std::vector<std::string> printed;

void store(
    const rcutils_log_location_t*, int, const char*, rcutils_time_point_value_t, const char* format, va_list* args) {
  std::va_list length_args;
  va_copy(length_args, *args);
  std::string text(static_cast<std::size_t>(std::vsnprintf(nullptr, 0, format, length_args)), '\0');
  va_end(length_args);
  std::vsnprintf(text.data(), text.size() + 1, format, *args);
  printed.push_back(text);
}

class SinkFixture {
public:
  spdlog::logger logger{"test", std::make_shared<RclcppSink>(rclcpp::get_logger("test"))};

  SinkFixture() {
    printed.clear();
    rcutils_logging_set_output_handler(store);
  }
  ~SinkFixture() { rcutils_logging_set_output_handler(previous_); }
  SinkFixture(const SinkFixture&) = delete;
  SinkFixture(SinkFixture&&) = delete;
  SinkFixture& operator=(const SinkFixture&) = delete;
  SinkFixture& operator=(SinkFixture&&) = delete;

  void warn(const spdlog::log_clock::duration time, const std::string& text) {
    logger.log(START + time, spdlog::source_loc{}, spdlog::level::warn, text);
  }

private:
  rcutils_logging_output_handler_t previous_ = rcutils_logging_get_output_handler();
};
} // namespace

TEST_CASE_METHOD(SinkFixture, "an hour of two warnings per payload prints three lines for each", "[log]") {
  constexpr int PAYLOADS = 36000;
  for (int payload = 0; payload < PAYLOADS; ++payload) {
    const auto time = payload * LIDAR_PERIOD;
    warn(time, "Registration lidar buffer limit reached.");
    warn(time, std::format("Dropping a LiDAR payload that ends {} ms after the previous one.", -15061.25 + payload));
  }
  logger.flush(); // now is years after START
  REQUIRE(printed == std::vector<std::string>{
                         "Registration lidar buffer limit reached.",
                         "Dropping a LiDAR payload that ends -15061.25 ms after the previous one.",
                         "Still repeating, 1201 more in 120.1 s: Registration lidar buffer limit reached.",
                         "Still repeating, 1201 more in 120.1 s: Dropping a LiDAR payload that ends -13860.25 ms after "
                         "the previous one.",
                         "Stopped repeating after 35999 more in 3599.9 s, the last: Dropping a LiDAR payload that ends "
                         "20937.75 ms after the previous one.",
                         "Stopped repeating after 35999 more in 3599.9 s, the last: Registration lidar buffer limit "
                         "reached.",
                     });
}

TEST_CASE_METHOD(SinkFixture, "a warning is printed again once it was away for more than MAX_REPEAT_GAP", "[log]") {
  warn(0s, "Odometry reset count: 1");
  warn(RclcppSink::MAX_REPEAT_GAP, "Odometry reset count: 2");
  warn(2 * RclcppSink::MAX_REPEAT_GAP + 1s, "Odometry reset count: 3");
  REQUIRE(printed == std::vector<std::string>{
                         "Odometry reset count: 1",
                         "Stopped repeating after 1 more in 120.0 s, the last: Odometry reset count: 2",
                         "Odometry reset count: 3",
                     });
}

TEST_CASE_METHOD(SinkFixture, "the same warning about two lidars is two warnings", "[log]") {
  warn(0s, "Merging without a scan in this payload from /lidars/jt128_rail_1");
  warn(0s, "Merging without a scan in this payload from /lidars/jt128_rail_2");
  REQUIRE(printed.size() == 2);
}

TEST_CASE_METHOD(SinkFixture, "a warning after the system clock stepped back is printed", "[log]") {
  warn(1h, "IMU /imu is stale: it has no sample yet. Payloads no longer wait for it.");
  warn(0s, "IMU /imu is stale: it has no sample yet. Payloads no longer wait for it.");
  REQUIRE(printed.size() == 2);
}
