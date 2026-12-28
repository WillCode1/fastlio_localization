#pragma once

#include <memory>
#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

// Shared NDT initialization for all local pose sources. All poses are T_map_imu, not T_map_lidar.
class NdtMatcher
{
public:
    using Cloud = pcl::PointCloud<pcl::PointXYZINormal>;
    static constexpr double kDefaultMinConfidence = 1.8;
    struct Options
    {
        double search_x = 5.0, search_y = 5.0, search_yaw_deg = 60.0;
        void validate() const;
    };
    struct Result
    {
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        double confidence = 0;
        int candidates = 0, trials = 0;
        bool accepted = false;
    };

    explicit NdtMatcher(const Cloud &map, double min_confidence = kDefaultMinConfidence);
    ~NdtMatcher();
    Result match(const Cloud &scan, const Eigen::Matrix4d &imu_from_lidar,
                 const Eigen::Matrix4d &seed, const Options &options);

private:
    const double min_confidence_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
