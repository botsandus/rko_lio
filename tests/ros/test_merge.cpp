#include "latched_count.hpp"
#include "rko_lio/ros/base_node.hpp"
#include "rko_lio/ros/utils/time.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;
using rko_lio::core::Nsec;
using rko_lio::ros::BaseNode;
using rko_lio::tests::LatchedCount;

const std::vector<std::string> COVERS{"/lidars/jt128_cover_without_base", "/lidars/jt128_cover_front_without_base",
                                      "/lidars/jt128_cover_right_without_base",
                                      "/lidars/cover_jt128_rail_1_without_base"};
constexpr std::size_t COVER_RIGHT = 2;
const std::vector<std::size_t> ALL_COVERS{0, 1, 2, 3};
const std::vector<std::size_t> ALL_BUT_COVER_RIGHT{0, 1, 3};
const std::vector<std::size_t> ALL_BUT_COVER_FRONT{0, 2, 3};
constexpr Nsec PERIOD = 100ms;
// a grid point on the .x50 s phase; DRIFT is how much longer than PERIOD a drifting cover scans
constexpr Nsec GRID = 1'797'033'675'050'000'000ns;
constexpr Nsec DRIFT = 310us;
constexpr Nsec MAX_STAMP_JITTER = 5ms;
constexpr std::size_t MAX_OFF_GRID_SCANS = 10;
// 10 minutes: a lidar drifting 0.31 ms a scan comes back to the grid 18 times
constexpr std::int64_t SCANS = 6000;

struct Scan {
  std::size_t lidar = 0;
  std::int64_t n = 0; // the lidar's nth scan
  Nsec stamp{0};
  Nsec arrival{0};
};

using Scans = std::set<std::pair<std::size_t, std::int64_t>>; // lidar, n

struct Merge {
  std::unique_ptr<BaseNode> lio;
  std::map<std::pair<std::size_t, Nsec>, std::int64_t> n_of_stamp;
  std::map<std::pair<std::size_t, std::int64_t>, Nsec> stamp_of;
  Scans fed;
  Scans before_grid; // fed while the merge had no grid: never merged
  std::map<std::pair<std::size_t, std::int64_t>, std::optional<Nsec>> grid_when_fed;
  Scans merged;
  std::size_t merged_twice = 0;
  std::size_t payloads = 0;
  std::size_t payloads_off_one_grid_point = 0; // a scan more than MAX_STAMP_JITTER from the payload's grid point

  explicit Merge(const std::vector<std::string>& topics) {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
    rclcpp::NodeOptions options;
    options.parameter_overrides({{"imu_topic", "/imu"},
                                 {"lidar_topics", topics},
                                 {"base_frame", "base"},
                                 {"publish_odom", false},
                                 {"publish_odom_tf", false}});
    lio = std::make_unique<BaseNode>("merge_test", options, true);
    for (BaseNode::MultiLidarInput& in : lio->multi_lidar_inputs) {
      in.lidar2base = Sophus::SE3s{};
    }
  }

  // Feeds the scans in arrival order, taking each merged payload out of the registration buffer, which never registers
  // without an IMU.
  void feed(std::vector<Scan> scans) {
    std::ranges::stable_sort(scans, {}, &Scan::arrival);
    for (const Scan& scan : scans) {
      fed.insert({scan.lidar, scan.n});
      n_of_stamp[{scan.lidar, scan.stamp}] = scan.n;
      stamp_of[{scan.lidar, scan.n}] = scan.stamp;
      if (!lio->merge_grid) {
        before_grid.insert({scan.lidar, scan.n});
      }
      grid_when_fed[{scan.lidar, scan.n}] = lio->merge_grid;
      lio->multi_lidar_callback(cloud(scan), scan.lidar);
      const std::scoped_lock lock(lio->buffer_mutex);
      for (; !lio->lidar_buffer.empty(); lio->lidar_buffer.pop()) {
        take(lio->lidar_buffer.front());
      }
    }
  }

  // every scan of these lidars fed once the merge had a grid
  Scans after_grid(const std::vector<std::size_t>& lidars) const {
    Scans scans;
    std::ranges::copy_if(fed, std::inserter(scans, scans.end()), [&](const auto& scan) {
      return std::ranges::find(lidars, scan.first) != lidars.end() && !before_grid.contains(scan);
    });
    return scans;
  }

  Scans merged_of(const std::size_t lidar) const {
    Scans scans;
    std::ranges::copy_if(merged, std::inserter(scans, scans.end()),
                         [&](const auto& scan) { return scan.first == lidar; });
    return scans;
  }

  // ten points 9 ms apart from the header stamp, at x = 10 * (lidar + 1)
  static sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud(const Scan& scan) {
    auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
    msg->header.stamp = rko_lio::ros::utils::to_ros_time(scan.stamp);
    sensor_msgs::PointCloud2Modifier modifier(*msg);
    modifier.setPointCloud2Fields(4, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
                                  sensor_msgs::msg::PointField::FLOAT32, "z", 1, sensor_msgs::msg::PointField::FLOAT32,
                                  "t", 1, sensor_msgs::msg::PointField::UINT32);
    modifier.resize(10);
    sensor_msgs::PointCloud2Iterator<float> x(*msg, "x");
    sensor_msgs::PointCloud2Iterator<float> y(*msg, "y");
    sensor_msgs::PointCloud2Iterator<float> z(*msg, "z");
    sensor_msgs::PointCloud2Iterator<std::uint32_t> t(*msg, "t");
    for (std::uint32_t i = 0; i < 10; ++i, ++x, ++y, ++z, ++t) {
      *x = 10.0F * static_cast<float>(scan.lidar + 1);
      *y = static_cast<float>(i);
      *z = 1;
      *t = i * 9'000'000;
    }
    return msg;
  }

  void take(const rko_lio::ros::LidarPayload& payload) {
    ++payloads;
    const Nsec grid = *lio->merge_grid;
    const Nsec first = payload.timestamps.front().min;
    const Nsec grid_point = grid + std::llround(std::chrono::duration<double>(first - grid) / PERIOD) * PERIOD;
    bool off_one_grid_point = false;
    for (std::size_t cloud = 0; cloud < payload.clouds.size(); ++cloud) {
      const auto lidar = static_cast<std::size_t>(std::lround(payload.clouds[cloud].front().x() / 10)) - 1;
      const Nsec stamp = payload.timestamps[cloud].min;
      off_one_grid_point |= std::chrono::abs(stamp - grid_point) > MAX_STAMP_JITTER;
      merged_twice += merged.insert({lidar, n_of_stamp.at({lidar, stamp})}).second ? 0 : 1;
    }
    payloads_off_one_grid_point += off_one_grid_point ? 1 : 0;
  }
};

// A lidar's scans: the nth stamped first + n * period, plus jitter from the second on, arriving a scan later plus 0 to
// 80 ms.
std::vector<Scan>
lidar_scans(const std::size_t lidar, const Nsec first, const Nsec period, const Nsec jitter, std::mt19937& rng) {
  std::uniform_int_distribution<std::int64_t> jitter_ns(-jitter.count(), jitter.count());
  std::uniform_int_distribution<std::int64_t> latency_ns(0, 80'000'000);
  std::vector<Scan> scans;
  for (std::int64_t n = 0; n < SCANS; ++n) {
    const Nsec stamp = first + n * period + (n == 0 ? 0ns : Nsec(jitter_ns(rng)));
    scans.push_back({.lidar = lidar, .n = n, .stamp = stamp, .arrival = stamp + PERIOD + Nsec(latency_ns(rng))});
  }
  return scans;
}

// Phase-locked lidars: on GRID, within 0.06 ms.
std::vector<Scan> locked_scans(const std::vector<std::size_t>& lidars, std::mt19937& rng) {
  std::vector<Scan> scans;
  for (const std::size_t lidar : lidars) {
    std::ranges::move(lidar_scans(lidar, GRID, PERIOD, 60us, rng), std::back_inserter(scans));
  }
  return scans;
}

// zenoh must not be torn down at process exit
class RclcppShutdown : public Catch::EventListenerBase {
public:
  using Catch::EventListenerBase::EventListenerBase;
  void testRunEnded(const Catch::TestRunStats& /*stats*/) override { rclcpp::shutdown(); }
};
CATCH_REGISTER_LISTENER(RclcppShutdown)

bool on_grid(const Nsec stamp) {
  const auto periods = std::llround(std::chrono::duration<double>(stamp - GRID) / PERIOD);
  return std::chrono::abs(stamp - GRID - periods * PERIOD) <= MAX_STAMP_JITTER;
}
} // namespace

TEST_CASE("a phase-locked set of covers merges every scan into one payload a period", "[merge]") {
  for (const std::vector<std::size_t>& lidars : {ALL_COVERS, ALL_BUT_COVER_RIGHT, std::vector<std::size_t>{0, 1}}) {
    std::vector<std::string> topics;
    std::vector<std::size_t> inputs;
    for (const std::size_t lidar : lidars) {
      inputs.push_back(topics.size());
      topics.push_back(COVERS[lidar]);
    }
    std::mt19937 rng(7);
    Merge merge(topics);
    merge.feed(locked_scans(inputs, rng));
    CAPTURE(lidars.size());
    REQUIRE(merge.lio->merge_grid == GRID);
    REQUIRE(merge.merged == merge.after_grid(inputs));
    REQUIRE(merge.merged.size() >= inputs.size() * (SCANS - 1));
    REQUIRE(merge.merged_twice == 0);
    REQUIRE(merge.payloads == merge.merged.size() / inputs.size());
    REQUIRE(merge.payloads_off_one_grid_point == 0);
  }
}

TEST_CASE("a cover drifting 0.31 ms a scan is merged only on the grid and the other covers merge every scan",
          "[merge]") {
  for (const Nsec drift : std::vector<Nsec>{DRIFT, -DRIFT}) {
    for (const Nsec start_offset : std::vector<Nsec>{0ms, 4ms, 5200us, 50ms, 95ms, -5200us}) {
      std::mt19937 rng(11);
      std::vector<Scan> scans = locked_scans(ALL_BUT_COVER_RIGHT, rng);
      std::ranges::move(lidar_scans(COVER_RIGHT, GRID + start_offset, PERIOD + drift, 0ns, rng),
                        std::back_inserter(scans));
      Merge merge(COVERS);
      merge.feed(scans);
      CAPTURE(drift.count(), start_offset.count());
      REQUIRE(merge.lio->merge_grid == GRID);
      // each time cover_right comes back to the grid, its first scan can come after its payload was merged without it
      for (const auto& scan : merge.after_grid({COVER_RIGHT})) {
        const Nsec stamp = merge.stamp_of.at(scan);
        if (stamp > GRID + (SCANS - 1) * PERIOD) {
          break; // the other covers have sent their last scan
        }
        const bool first_back = !on_grid(stamp - PERIOD - drift);
        CAPTURE(scan.second);
        REQUIRE((merge.merged.contains(scan) == on_grid(stamp) || first_back));
      }
      for (const std::size_t lidar : ALL_BUT_COVER_RIGHT) {
        REQUIRE(merge.merged_of(lidar) == merge.after_grid({lidar}));
      }
      REQUIRE(merge.merged_twice == 0);
      REQUIRE(merge.payloads_off_one_grid_point == 0);
    }
  }
}

TEST_CASE("off-grid stamps: a run of any length skips those scans and at most the first one back", "[merge]") {
  constexpr std::int64_t FIRST = 1000;
  struct Run {
    Nsec offset;
    std::int64_t scans;
    // scans of cover_front from FIRST on that are not merged: once a lidar is absent after 3 skipped scans, its first
    // scan back can come after its payload was merged without it
    std::size_t min_missing;
    std::size_t max_missing;
  };
  for (const Run run : std::vector<Run>{{5ms, 10, 0, 0},
                                        {-5ms, 10, 0, 0},
                                        {5001us, 1, 1, 1},
                                        {5001us, 9, 9, 10},
                                        {5001us, 600, 600, 601},
                                        {-5001us, 1, 1, 1},
                                        {-5001us, 9, 9, 10},
                                        {-5001us, 600, 600, 601},
                                        {20ms, 1, 1, 1},
                                        {20ms, 9, 9, 10},
                                        {20ms, 600, 600, 601}}) {
    std::mt19937 rng(13);
    std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
    for (Scan& scan : scans) {
      if (scan.lidar == 1 && scan.n >= FIRST && scan.n < FIRST + run.scans) {
        scan.stamp = GRID + scan.n * PERIOD + run.offset;
        scan.arrival = scan.stamp + PERIOD;
      }
    }
    Merge merge(COVERS);
    merge.feed(scans);
    CAPTURE(run.offset.count(), run.scans);
    for (const std::size_t lidar : ALL_BUT_COVER_FRONT) {
      REQUIRE(merge.merged_of(lidar) == merge.after_grid({lidar}));
    }
    Scans missing;
    std::ranges::set_difference(merge.after_grid({1}), merge.merged_of(1), std::inserter(missing, missing.end()));
    REQUIRE(std::ranges::all_of(missing, [&](const auto& scan) { return scan.second >= FIRST; }));
    REQUIRE(missing.size() >= run.min_missing);
    REQUIRE(missing.size() <= run.max_missing);
    REQUIRE(merge.merged_twice == 0);
    REQUIRE(merge.payloads_off_one_grid_point == 0);
  }
}

TEST_CASE("a cover silent for 2 s is merged again on its return, and the others lose no scan", "[merge]") {
  std::mt19937 rng(17);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  std::erase_if(scans, [](const Scan& scan) { return scan.lidar == 1 && scan.n >= 1000 && scan.n < 1020; });
  Merge merge(COVERS);
  merge.feed(scans);
  for (const std::size_t lidar : ALL_BUT_COVER_FRONT) {
    REQUIRE(merge.merged_of(lidar) == merge.after_grid({lidar}));
  }
  Scans missing;
  std::ranges::set_difference(merge.after_grid({1}), merge.merged_of(1), std::inserter(missing, missing.end()));
  REQUIRE(missing.size() <= 1);
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

TEST_CASE("every cover silent for 5 s, as in a driver restart, loses no scan", "[merge]") {
  std::mt19937 rng(19);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  std::erase_if(scans, [](const Scan& scan) { return scan.n >= 1000 && scan.n < 1050; });
  Merge merge(COVERS);
  merge.feed(scans);
  REQUIRE(merge.merged == merge.after_grid(ALL_COVERS));
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

TEST_CASE("a cover off the grid while the others are silent is merged again on its return", "[merge]") {
  std::mt19937 rng(31);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  std::erase_if(scans, [](const Scan& scan) { return scan.lidar != 1 && scan.n >= 1000 && scan.n < 1050; });
  for (Scan& scan : scans) {
    if (scan.lidar == 1 && scan.n >= 1000 && scan.n < 1010) {
      scan.stamp = GRID + scan.n * PERIOD + 20ms;
      scan.arrival = scan.stamp + PERIOD;
    }
  }
  Merge merge(COVERS);
  merge.feed(scans);
  // of each cover at most the first scan back is lost, and cover_front's 10 off the grid
  for (const std::size_t lidar : ALL_COVERS) {
    Scans missing;
    std::ranges::set_difference(merge.after_grid({lidar}), merge.merged_of(lidar),
                                std::inserter(missing, missing.end()));
    const std::size_t off_grid = lidar == 1 ? 10 : 0;
    CAPTURE(lidar);
    REQUIRE(missing.size() >= off_grid);
    REQUIRE(missing.size() <= off_grid + 1);
  }
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

// A correction of the clock the lidars follow pulls them off the grid for some seconds. The merge used to leave such a
// lidar out until the node restarted, so the odometry ran on the one lidar that had stayed.
TEST_CASE("covers pulled off the grid for 15 s while one stays on it are merged again on their return", "[merge]") {
  constexpr std::int64_t FIRST = 1000;
  constexpr std::int64_t PULLED = 150;
  const std::map<std::size_t, Nsec> pulled_by{{0, -28553us}, {1, -40931us}, {COVER_RIGHT, -28264us}};
  std::mt19937 rng(41);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  for (Scan& scan : scans) {
    if (pulled_by.contains(scan.lidar) && scan.n >= FIRST && scan.n < FIRST + PULLED) {
      scan.stamp += pulled_by.at(scan.lidar);
    }
  }
  Merge merge(COVERS);
  merge.feed(scans);
  REQUIRE(merge.lio->merge_grid == GRID);
  REQUIRE(merge.merged_of(3) == merge.after_grid({3}));
  for (const auto& [lidar, offset] : pulled_by) {
    for (const auto& scan : merge.after_grid({lidar})) {
      CAPTURE(lidar, scan.second);
      const bool pulled = scan.second >= FIRST && scan.second < FIRST + PULLED;
      const bool first_back = scan.second == FIRST + PULLED;
      REQUIRE((merge.merged.contains(scan) == !pulled || first_back));
    }
  }
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

TEST_CASE("every cover stepped off the grid together, as in a PTP step, is merged again on the new grid", "[merge]") {
  constexpr std::int64_t STEP_AT = 1000;
  constexpr Nsec STEP = 1234ms;
  std::mt19937 rng(37);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  for (Scan& scan : scans) {
    if (scan.n >= STEP_AT) {
      scan.stamp += STEP;
      scan.arrival += STEP;
    }
  }
  Merge merge(COVERS);
  merge.feed(scans);
  // the new grid is one of the covers' first scans after the restart: on the stepped phase, within their jitter
  REQUIRE(merge.lio->merge_grid);
  const Nsec new_grid = *merge.lio->merge_grid;
  const Nsec from_stepped = new_grid - (GRID + STEP);
  REQUIRE(std::chrono::abs(from_stepped -
                           std::llround(std::chrono::duration<double>(from_stepped) / PERIOD) * PERIOD) <= 60us);
  // every cover's scans before the step, and every scan fed once the merge had the new grid
  for (const std::size_t lidar : ALL_COVERS) {
    Scans before_step;
    Scans after_relearn;
    for (const auto& scan : merge.after_grid({lidar})) {
      if (scan.second < STEP_AT) {
        before_step.insert(scan);
      } else if (merge.grid_when_fed.at(scan) == new_grid) {
        after_relearn.insert(scan);
      }
    }
    REQUIRE(std::ranges::includes(merge.merged_of(lidar), before_step));
    REQUIRE(std::ranges::includes(merge.merged_of(lidar), after_relearn));
    REQUIRE(after_relearn.size() >= static_cast<std::size_t>(SCANS - STEP_AT - 2 * MAX_OFF_GRID_SCANS));
  }
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

TEST_CASE("a cover that never sends: nothing is merged", "[merge]") {
  std::mt19937 rng(29);
  Merge merge(COVERS);
  merge.feed(locked_scans(ALL_BUT_COVER_RIGHT, rng));
  REQUIRE_FALSE(merge.lio->merge_grid);
  REQUIRE(merge.payloads == 0);
}

TEST_CASE("lidar_count is 0 without a grid, and loses and regains a silent cover", "[merge]") {
  std::mt19937 rng(41);
  std::vector<Scan> scans = locked_scans(ALL_COVERS, rng);
  std::erase_if(scans, [](const Scan& scan) { return scan.lidar == 1 && scan.n >= 20 && scan.n < 40; });
  for (Scan& scan : scans) {
    if (scan.n >= 60) {
      scan.stamp += 40ms;
      scan.arrival += 40ms;
    }
  }
  const auto scans_of = [&scans](const std::int64_t first, const std::int64_t last) {
    std::vector<Scan> part;
    std::ranges::copy_if(scans, std::back_inserter(part),
                         [&](const Scan& scan) { return scan.n >= first && scan.n < last; });
    return part;
  };
  Merge merge(COVERS);
  LatchedCount lidar_count(merge.lio->lidar_count_publisher->get_topic_name());
  REQUIRE(lidar_count.becomes(0));
  merge.feed(scans_of(0, 20));
  REQUIRE(lidar_count.becomes(4));
  merge.feed(scans_of(20, 40));
  REQUIRE(lidar_count.becomes(3));
  merge.feed(scans_of(40, 60));
  REQUIRE(lidar_count.becomes(4));
  // every cover off the grid, until the merge starts over
  merge.feed(scans_of(60, 60 + MAX_OFF_GRID_SCANS));
  REQUIRE(lidar_count.becomes(0));
  merge.feed(scans_of(60 + MAX_OFF_GRID_SCANS, 80));
  REQUIRE(lidar_count.becomes(4));
}

TEST_CASE("the grid is the phase most first scans share, a whole number of periods apart or not", "[merge]") {
  std::mt19937 rng(23);
  std::vector<Scan> scans = locked_scans({1, 2}, rng);
  std::ranges::move(lidar_scans(0, GRID + 50ms, PERIOD, 60us, rng), std::back_inserter(scans));
  std::ranges::move(lidar_scans(3, GRID + 300ms, PERIOD, 60us, rng), std::back_inserter(scans));
  // it stops with the others
  std::erase_if(scans, [](const Scan& scan) { return scan.lidar == 3 && scan.n >= SCANS - 3; });
  Merge merge(COVERS);
  merge.feed(scans);
  REQUIRE(merge.lio->merge_grid == GRID);
  REQUIRE(merge.merged == merge.after_grid({1, 2, 3}));
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}

TEST_CASE("two covers on each of two phases: the grid is the first listed's", "[merge]") {
  std::mt19937 rng(23);
  std::vector<Scan> scans = locked_scans({2, 3}, rng);
  for (const std::size_t lidar : std::vector<std::size_t>{0, 1}) {
    std::ranges::move(lidar_scans(lidar, GRID + 50ms, PERIOD, 60us, rng), std::back_inserter(scans));
  }
  Merge merge(COVERS);
  merge.feed(scans);
  REQUIRE(merge.lio->merge_grid == GRID + 50ms);
  REQUIRE(merge.merged == merge.after_grid({0, 1}));
  REQUIRE(merge.merged_twice == 0);
  REQUIRE(merge.payloads_off_one_grid_point == 0);
}
