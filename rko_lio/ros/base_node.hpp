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

#pragma once
#include "rko_lio/core/lio.hpp"
#include "rko_lio/ros/utils/point_cloud_read.hpp"
// stl
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>
// ros
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

namespace rko_lio::ros {

// one scan per lidar: one, or several when merging
struct LidarPayload {
  std::vector<core::Timestamps> timestamps; // per cloud, each with its own min/max
  std::vector<core::Vector3sVector> clouds;
  std::vector<Sophus::SE3s> lidar2base; // per cloud
  // node clock minus the payload end, on entering rko_lio's callback, or merging, at the merge
  core::Nsec upstream{0};
  // merging: arrival and ready of the scan that completes the payload
  std::chrono::steady_clock::time_point arrival; // entering rko_lio's callback
  std::chrono::steady_clock::time_point ready;   // points converted from the message

  core::Nsec start() const { return core::payload_span(timestamps).start; }
  core::Nsec end() const { return core::payload_span(timestamps).end; }
  std::size_t point_count() const { return core::point_count(clouds); }
};

// published as a number in rko_lio/metrics
enum class PayloadStatus : std::uint8_t {
  ok,                 // registered, odometry published
  skipped,            // a fragment, a payload ending too soon after the previous, or a lidar scan the merge drops
  buffer_full,        // the oldest buffered payload, dropped at max_lidar_buffer_size
  input_error,        // core::InputError
  registration_error, // core::RegistrationError
};

// One per IMU topic (imu_topic, or each entry of imu_topics). imu2base is written once, by that IMU's callback, before
// its first sample is buffered. All other fields are guarded by buffer_mutex.
struct ImuInput {
  std::string topic;
  std::optional<Sophus::SE3s> imu2base; // looked up from tf once, on the first sample
  std::deque<core::ImuControl> buffer;
  std::optional<core::Nsec> newest_time;
  // no sample yet, or newest_time more than MAX_IMU_LAG older than the newest IMU sample or latest_wheel_odom
  bool stale = false;
  std::optional<core::Nsec> stale_from; // newest_time when it went stale
  bool ahead = false; // its newest sample was dropped as stamped more than MAX_IMU_LEAD after newest_lidar_end
  // Reset every LATE_IMU_LOG_PERIOD. used_samples were fed to the LIO, late_samples were dropped as older than
  // fed_until.
  std::size_t used_samples = 0;
  std::size_t late_samples = 0;
};

// Whether a payload ending at end can register: some IMU has a sample past end, and either every IMU that is not stale
// has one, or min_samples is set and the buffers hold at least that many samples stamped in [fed_until, end). With
// every IMU stale against latest_wheel_odom, it is enough that latest_wheel_odom is past end. inputs must not be empty.
bool imus_cover(const std::span<const ImuInput> inputs,
                const core::Nsec fed_until,
                const core::Nsec end,
                const std::optional<std::size_t> min_samples,
                const std::optional<core::Nsec> latest_wheel_odom = std::nullopt);

class BaseNode {
public:
  // merge state: touched only by the lidar callbacks, which never run at once (one mutually exclusive callback group)
  struct MultiLidarInput {
    std::string topic;
    std::optional<Sophus::SE3s> lidar2base; // from tf on its first scan: the lidars are rigid
    core::ScanFragmentCheck fragment_check;
    // payload index of the latest scan of this lidar placed in a payload, as in the keys of open_payloads
    std::optional<std::int64_t> latest_index;
    std::optional<std::int64_t> absent_from;
  };

  // from tf on the first message, its header's frame to the base frame
  std::optional<Sophus::SE3s> extrinsic_lidar2base;

  std::unique_ptr<core::LIO> lio;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster;
  core::Nsec publish_map_after = std::chrono::seconds(1);
  rclcpp::Node::SharedPtr node;
  utils::LidarTime lidar_time;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener; // after tf_buffer: its thread writes to it until destroyed

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_publisher;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr frame_publisher;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_publisher;
  rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr reset_count_publisher;
  rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr lidar_count_publisher;
  rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr imu_count_publisher;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr metrics_publisher;

  std::string lidar_topic;
  std::vector<std::string> lidar_topics; // set instead of lidar_topic: these lidars are merged into one payload
  std::string base_frame;
  std::string odom_frame = "odom";
  std::string guess_frame; // set instead of the IMU topics: base_frame's tf motion in it is ICP's initial guess
  std::string odom_topic = "rko_lio/odom";
  std::string map_topic = "rko_lio/local_map";
  std::string deskewed_scan_topic = "rko_lio/deskewed_scan";

  std::mutex local_map_mutex;

  bool publish_odom = true;
  bool publish_odom_tf = true;
  bool invert_odom_tf = false;
  bool publish_deskewed_scan = false;
  bool publish_local_map = false;
  bool reset_on_registration_error = false;
  bool bridge_payload_gaps = false;
  // Set: a payload with too few IMU samples starts ICP from the motion of base_frame on wheel_odom_topic, and payloads
  // stop waiting for IMUs that fall silent while that topic goes on.
  bool wheel_odom_fallback = false;
  std::string wheel_odom_topic;
  std::unique_ptr<tf2_ros::Buffer> wheel_odom_buffer; // set with wheel_odom_fallback: base_frame in the wheel odometry

  // ~/reset sets it; the next registration resets the odometry first, on the registration thread
  std::atomic<bool> reset_requested = false;
  std::size_t reset_count = 0;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service;

  std::mutex buffer_mutex;
  std::condition_variable_any registration_wakeup;
  // Set online: a payload can register on this many samples before every IMU is past its end. Unset offline: a payload
  // waits for every IMU that is not stale, so a run on one bag gives the same odometry every time.
  const std::optional<std::size_t> min_imu_samples;
  std::atomic<bool> can_register = false; // imus_cover() holds for the oldest buffered payload
  std::atomic<bool> registration_busy = false;
  std::vector<ImuInput> imu_inputs;
  std::uint32_t imu_count = 0; // as last published: the IMUs with a sample that are not stale
  // End of the last payload whose IMU samples were fed to the LIO. A sample stamped before it is late, and is dropped
  // and counted.
  core::Nsec fed_until{0};
  std::optional<core::Nsec> latest_wheel_odom; // stamp of the last message on wheel_odom_topic; guarded by buffer_mutex
  std::optional<core::Nsec> newest_lidar_end;  // end of the payload last added to lidar_buffer
  std::queue<LidarPayload> lidar_buffer;
  std::size_t max_lidar_buffer_size = 10;

  std::vector<MultiLidarInput> multi_lidar_inputs;
  // header stamp of each lidar's first scan, until merge_grid is set
  std::vector<std::optional<core::Nsec>> first_stamps;
  // A header stamp on the 100 ms grid the merge places scans on: payload index i holds the scans stamped near
  // merge_grid + i * 100 ms.
  std::optional<core::Nsec> merge_grid;
  std::size_t off_grid_scans = 0; // of all lidars, in a row stamped off merge_grid
  std::map<std::int64_t, std::vector<std::optional<LidarPayload>>> open_payloads; // one slot per lidar
  std::optional<std::int64_t> last_merged_payload_index;
  std::chrono::steady_clock::time_point late_imu_samples_logged; // registration thread only

  // last: joined (each stopped by its stop token) before the members they use are destroyed
  std::jthread map_publish_thread;
  std::jthread registration_thread;

  BaseNode(const std::string& node_name, const rclcpp::NodeOptions& options, const bool wait_for_every_imu);
  BaseNode(const BaseNode&) = delete;
  BaseNode(BaseNode&&) = delete;
  BaseNode& operator=(const BaseNode&) = delete;
  BaseNode& operator=(BaseNode&&) = delete;
  ~BaseNode() = default;

  // The base pose at end, from the last registered pose and base_frame's motion in frame since then; for the first
  // payload, base_frame's pose in frame. Waits up to MAX_TF_WAIT for the buffer to reach end, then throws
  // core::InputError.
  Sophus::SE3s pose_guess_from(const tf2_ros::Buffer& buffer, const std::string& frame, const core::Nsec end) const;

  // nullopt until tf has the frame; throws std::invalid_argument for an empty frame
  std::optional<Sophus::SE3s> lookup_extrinsic(const std::string& frame) const;

  // stamps the arrival first; throws core::InputError
  LidarPayload lidar_msg_to_payload(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
                                    const Sophus::SE3s& lidar2base) const;

  void publish_odometry() const;
  void publish_tf() const;
  void publish_deskewed_clouds(const std::vector<core::Vector3sVector>& deskewed_clouds) const;
  void publish_map_loop(const std::stop_token& stop);

  void reset_odometry();

  void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& imu_msg, const std::size_t input);
  // Call with buffer_mutex held. Updates each IMU's stale flag, logs when an IMU becomes stale or recovers, publishes
  // imu_count when it changes, and sets can_register.
  void update_can_register();
  // Call with buffer_mutex held. Feeds the LIO every buffered sample stamped before the payload end, in stamp order
  // across IMUs. Samples stamped before fed_until are dropped and counted as late.
  void feed_imu_before(const core::Nsec end);
  void wheel_odom_callback(const nav_msgs::msg::Odometry::ConstSharedPtr& odom_msg);
  void lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg);
  // Merges the lidars of lidar_topics, which must be phase-locked: they share one clock and each scans once per 100 ms
  // at one phase. Once every lidar has sent a scan, the merge takes the phase most of their first scans share, a tie
  // going to the first listed, and places each scan by its header stamp in the payload of the nearest point of that
  // phase's 100 ms grid, at most one scan per lidar. A scan stamped more than 5 ms from the grid is dropped. After 10
  // such scans in a row per lidar, with none on the grid between them, the merge starts over as at startup.
  void multi_lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg, const std::size_t input);
  void merge_ready_payloads();
  // The lidars payloads wait for; 0 while the merge has no grid. Call when either changes.
  void publish_lidar_count() const;
  void add_to_lidar_buffer(LidarPayload payload);
  void registration_loop(const std::stop_token& stop);

  void publish_metrics(const LidarPayload& payload,
                       const std::chrono::steady_clock::time_point registration_start,
                       const PayloadStatus status,
                       const core::PayloadStats& stats) const;
};

} // namespace rko_lio::ros
