#pragma once
#include <chrono>
#include <cstddef>
#include <format>
#include <map>
#include <mutex>
#include <rclcpp/logger.hpp>
#include <rclcpp/logging.hpp>
#include <regex>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>
#include <string>

namespace rko_lio::ros::utils {

// Prints at most three lines for a run, that is messages that differ only in their numbers, each within MAX_REPEAT_GAP
// of the one before: its first message, once it has lasted MAX_REPEAT_GAP that it is still repeating, and after its
// end, at the next message or flush, how many there were.
class RclcppSink : public spdlog::sinks::base_sink<std::mutex> {
public:
  // longer than the nodes' 60 s between two reports of late IMU samples, so those are one run too
  static constexpr std::chrono::minutes MAX_REPEAT_GAP{2};

  explicit RclcppSink(rclcpp::Logger logger) : logger_(std::move(logger)) {}

protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    print_ended_runs(msg.time);
    const std::string text(msg.payload.begin(), msg.payload.end());
    const auto [entry, starts_run] =
        runs_.try_emplace(without_numbers(text), Run{.level = msg.level, .first = msg.time, .last = msg.time});
    if (starts_run) {
      print(msg.level, text);
      return;
    }
    Run& run = entry->second;
    ++run.repeats;
    run.last = msg.time;
    run.last_text = text;
    if (!run.printed_repeating && run.last - run.first > MAX_REPEAT_GAP) {
      print(run.level, std::format("Still repeating, {} more in {:.1f} s: {}", run.repeats, run.seconds(), text));
      run.printed_repeating = true;
    }
  }
  void flush_() override { print_ended_runs(spdlog::log_clock::now()); }

private:
  struct Run {
    spdlog::level::level_enum level;
    spdlog::log_clock::time_point first;
    spdlog::log_clock::time_point last;
    std::size_t repeats = 0;
    std::string last_text;
    bool printed_repeating = false;

    double seconds() const { return std::chrono::duration<double>(last - first).count(); }
  };

  // digits inside a name stay, so rail_1 and rail_2 are not the same message
  static std::string without_numbers(const std::string& text) {
    static const std::regex number(R"([-+]?\b\d+(\.\d+)?(e[-+]?\d+)?\b)");
    return std::regex_replace(text, number, "#");
  }

  void print_ended_runs(const spdlog::log_clock::time_point now) {
    std::erase_if(runs_, [&](const auto& entry) {
      const Run& run = entry.second;
      // abs: a step of the system clock ends every run
      if (std::chrono::abs(now - run.last) <= MAX_REPEAT_GAP) {
        return false;
      }
      if (run.repeats > 0) {
        print(run.level, std::format("Stopped repeating after {} more in {:.1f} s, the last: {}", run.repeats,
                                     run.seconds(), run.last_text));
      }
      return true;
    });
  }

  void print(const spdlog::level::level_enum level, const std::string& text) {
    switch (level) {
    case spdlog::level::trace:
    case spdlog::level::debug:
      RCLCPP_DEBUG_STREAM(logger_, text);
      break;
    case spdlog::level::warn:
      RCLCPP_WARN_STREAM(logger_, text);
      break;
    case spdlog::level::err:
      RCLCPP_ERROR_STREAM(logger_, text);
      break;
    case spdlog::level::critical:
      RCLCPP_FATAL_STREAM(logger_, text);
      break;
    case spdlog::level::info:
    case spdlog::level::off:
    case spdlog::level::n_levels:
    default:
      RCLCPP_INFO_STREAM(logger_, text);
      break;
    }
  }

  rclcpp::Logger logger_;
  std::map<std::string, Run> runs_;
};

} // namespace rko_lio::ros::utils
