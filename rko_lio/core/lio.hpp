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

/**
 * @file lio.hpp
 * Core LIO class and utilities for RKO-LIO.
 */

#pragma once
#include "util.hpp"
#include "voxel_hash_map.hpp"

#include <tbb/task_arena.h>

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>

/** Core namespace containing LIO data structures and state definitions. */
namespace rko_lio::core {
/** Core LiDAR-inertial odometry algorithm class. */
class LIO {
public:
  /** Configuration parameters for odometry. */
  struct Config {
    /** Enable scan deskewing. */
    bool deskew = true;

    /** Deskew with one transform per distinct point stamp, for lidars whose points share exact stamps. */
    bool deskew_per_stamp = false;

    /** Maximum number of ICP iterations. */
    size_t max_iterations = 100;

    /** Size of voxel grid (m). */
    Scalar voxel_size = 1.0;

    /** Maximum lidar range (m). */
    Scalar max_range = 100.0;

    /** Minimum lidar range (m). */
    Scalar min_range = 1.0;

    /** ICP convergence threshold. */
    Scalar convergence_criterion = 1e-5;

    /** Max distance for correspondences (m). */
    Scalar max_correspondence_distance = 0.5;

    /** Thread count for data association (0 = automatic). */
    int max_num_threads = 0;

    /** Enable initialization phase. */
    bool initialization_phase = false;

    /** Enable double downsampling. */
    bool double_downsample = true;

    /** Restrict the pose to x, y and yaw. */
    bool flat = false;
  };

  /** Configuration parameters. */
  Config config;

  /** Local map. */
  VoxelHashMap map;

  /** Bounds ICP parallelism to max_num_threads without touching any other TBB user in the process. */
  tbb::task_arena arena;

  /** Current LiDAR state estimate. */
  State lidar_state;

  struct ImuOrientation {
    Sophus::SO3s rotation;
    /** Time of the last IMU measurement propagated into `rotation`. */
    Nsec time{0};
  };

  /** Base-frame orientation propagated from IMU measurements, for gravity compensation. Runs ahead of `lidar_state`
   *  between payloads; reset to the optimized lidar orientation after each successful registration.
   */
  ImuOrientation imu;

  /** IMU bias estimates when initialization is enabled. */
  ImuBias imu_bias;

  /** IMU measurement statistics since last LiDAR frame. */
  IntervalStats interval_stats;

  /** What the last payload given to `register_payload` had; its ICP fields stay zero if no ICP ran. */
  PayloadStats payload_stats;

  explicit LIO(const Config& config_);

  /** Add an IMU measurement expressed in the base frame. */
  void add_imu_measurement(const ImuControl& base_imu);

  /**
   * Add an IMU measurement expressed in the IMU frame and transform it
   * to the base frame using the given extrinsic calibration.
   * @param extrinsic_imu2base Extrinsic transform from IMU to base frame.
   * @param raw_imu Raw IMU measurement.
   * @param imu_index Identifies the IMU that produced raw_imu. Pass the same value for every sample of one IMU, because
   * its angular acceleration is taken from that IMU's previous sample.
   */
  void add_imu_measurement(const Sophus::SE3s& extrinsic_imu2base,
                           const ImuControl& raw_imu,
                           const std::size_t imu_index = 0);

  /**
   * Register a payload of at most one scan per lidar, as one pose at the payload's last point, applying deskewing
   * based on the initial motion guess and clipping points beyond valid range.
   * @param clouds One scan per lidar, each in its lidar's frame.
   * @param timestamps One entry per cloud: its own min/max, and its per-point timestamps if deskewing.
   * @param lidar2base One entry per cloud: the extrinsic from its lidar to the base frame.
   * @param pose_guess The base pose at the payload's last point to start ICP from, in place of the IMU's prediction;
   * deskewing then assumes a constant velocity up to it. For the first payload, the pose the odometry starts at.
   * @return The deskewed and clipped clouds, in the base frame; empty if the payload was skipped.
   */
  std::vector<Vector3sVector> register_payload(std::vector<Vector3sVector> clouds,
                                               const std::span<const Timestamps> timestamps,
                                               const std::span<const Sophus::SE3s> lidar2base,
                                               const std::optional<Sophus::SE3s>& pose_guess = std::nullopt);

  /** True if a payload ending at `payload_end` comes over a second after the last registered one; false before the
   *  first. */
  bool follows_gap(const Nsec payload_end) const;

  /** Restart, treating the next payload as if it were the first. Keeps the IMU bias estimates; forces
   *  `config.initialization_phase` off. */
  void restart();

private:
  /**
   * Initialize internal odometry state using the given lidar timestamp.
   * @param lidar_time Current lidar timestamp.
   */
  void initialize(const Nsec lidar_time);

  /** First-payload path: stamps state, brings the clouds to the base frame without deskewing, optionally seeds the map.
   */
  std::vector<Vector3sVector> bootstrap_first_payload(std::vector<Vector3sVector> clouds,
                                                      const std::span<const Sophus::SE3s> lidar2base,
                                                      const Nsec current_lidar_time);

  /** Motion prior for the coming payload, from the IMU interval average */
  MotionPrior motion_prior_from_imu(const Nsec current_lidar_time);

  /** Motion prior for the coming payload, at the constant velocity that takes the last state to `pose` */
  MotionPrior motion_prior_from_pose(const Sophus::SE3s& pose, const Nsec current_lidar_time) const;

  /** True if odometry initialization has been completed. */
  bool initialized_ = false;

  ScanFragmentCheck fragment_check_;

  /** The previous sample of one IMU, kept to difference its angular velocity into angular acceleration. */
  struct ImuHistory {
    Nsec last_real_imu_time;
    Eigen::Vector3s last_real_base_imu_ang_vel;
  };

  /** Keyed by the imu_index passed to add_imu_measurement. An entry is added with that IMU's first sample. */
  std::map<std::size_t, ImuHistory> imu_history_;
};

/** Nearest map point to `query` strictly within `max_distance`, or nullopt if there is none. Called concurrently. */
using NearestNeighbor =
    std::function<std::optional<Eigen::Vector3s>(const Eigen::Vector3s& query, const Scalar max_distance)>;

struct IcpResult {
  Sophus::SE3s pose;
  std::size_t iterations = 0;
  int correspondences = 0; // of the last iteration
  Scalar cost = 0;         // of the last iteration
};

/**
 * Point-to-point ICP with the ICP parameters of `config`.
 * @return The pose of the keypoints' frame in the map.
 * @throws RegistrationError if no keypoint has a neighbor.
 */
IcpResult icp(const Vector3sVector& keypoints,
              const NearestNeighbor& nearest_neighbor,
              const Sophus::SE3s& initial_guess,
              const LIO::Config& config);
} // namespace rko_lio::core
