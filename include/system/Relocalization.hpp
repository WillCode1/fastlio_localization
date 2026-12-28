#pragma once
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/ndt.h>
#include <pcl/registration/gicp.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/impl/pcl_base.hpp>
#include <pcl/filters/impl/voxel_grid.hpp>
#include <pcl/kdtree/impl/kdtree_flann.hpp>
#include "system/Header.h"
#include "GnssProcessor.hpp"
#include <cstdio>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include "global_localization/ndt_matcher.h"
#include "global_localization/bbs3d.h"
#include "global_localization/scancontext/Scancontext.h"


class Relocalization
{
public:
    Relocalization();
    ~Relocalization();
    void set_extrinsic(const V3D &transl, const M3D &rot);
    bool load_prior_map(const PointCloudType::Ptr &global_map);
    bool load_keyframe_descriptor(const std::string &path);
    bool run(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result, const double &lidar_beg_time);

    void set_init_pose(const V3D &position, double lidar_yaw);
    void set_lidar_extrinsic(const V3D &transl, const M3D &rot)
    {
        imu_from_lidar.topLeftCorner<3, 3>() = rot;
        imu_from_lidar.topRightCorner<3, 1>() = transl;
    }
    void set_gnss_pose(const GnssPose &pose, bool has_heading)
    {
        std::lock_guard<std::mutex> lock(gnss_mutex);
        have_gnss = std::isfinite(pose.timestamp) && pose.gnss_position.allFinite() &&
                    pose.gnss_quat.coeffs().allFinite() && pose.gnss_quat.norm() > 1e-8;
        if (!have_gnss) return;
        gnss_pose.timestamp = pose.timestamp;
        gnss_pose.gnss_position = pose.gnss_position;
        gnss_pose.gnss_quat = pose.gnss_quat;
        gnss_has_heading = has_heading;
    }
    void clear_gnss_pose()
    {
        std::lock_guard<std::mutex> lock(gnss_mutex);
        have_gnss = false;
    }
    bool recover_last_pose(FILE *file, const PointCloudType::Ptr &scan, Eigen::Matrix4d &result);
    void set_ndt_param(const double &_step_size, const double &_resolution);
    void set_gicp_param(bool _use_gicp, const double &filter_range, const double &gicp_ds, const double &search_radi, const double &tep, const double &fep, const double &fit_score);
    void add_keyframe_descriptor(const PointCloudType::Ptr thiskeyframe, const std::string &path);

    std::string algorithm_type = "UNKNOW";
    NdtMatcher::Options manual_options;
    double manual_initial_z = 0.0;
    double ndt_min_confidence = NdtMatcher::kDefaultMinConfidence;
    void update_imu_tilt(const V3D &rpy)
    {
        std::lock_guard<std::mutex> lock(manual_mutex);
        imu_tilt = rpy.head<2>();
        have_imu_tilt = imu_tilt.allFinite();
    }
    BBS3D bbs3d;

    pcl::PointCloud<PointXYZIRPYT>::Ptr trajectory_poses;
    std::shared_ptr<ScanContext::SCManager> sc_manager; // scan context

private:
    bool refine_bbs3d(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result);
    bool run_bbs3d(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result);
    bool run_scan_context(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result);
    bool run_gnss_relocalization(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result, double time);
    bool run_manually_set(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result);
    bool match_seed(const char *source, const PointCloudType::Ptr &scan, const Eigen::Matrix4d &seed,
                    const NdtMatcher::Options &options, Eigen::Matrix4d &result);

    std::mutex gnss_mutex;
    GnssPose gnss_pose;
    bool have_gnss = false, gnss_has_heading = false;
    Eigen::Matrix4d extrinsic_imu2gnss;
    Eigen::Matrix4d imu_from_lidar = Eigen::Matrix4d::Identity();
    std::mutex manual_mutex;
    V3D manual_position = V3D::Zero();
    Eigen::Vector2d imu_tilt = Eigen::Vector2d::Zero();
    bool have_imu_tilt = false;
    double manual_yaw = 0;
    std::atomic<bool> prior_pose_inited{false};
    std::unique_ptr<NdtMatcher> matcher;

    // Only BBS3D uses the original PCL refinement.
    double step_size = 0.1;
    double resolution = 1;

    // gicp
    bool use_gicp = true;
    double filter_range = 80;
    double gicp_downsample = 0.2;
    double search_radius = 0.2;
    double teps = 0.001;
    double feps = 0.001;
    double fitness_score = 0.3;

    pcl::VoxelGrid<PointType> voxel_filter;
    pcl::NormalDistributionsTransform<PointType, PointType> ndt;
    pcl::GeneralizedIterativeClosestPoint<PointType, PointType> gicp;
};

Relocalization::Relocalization()
{
    sc_manager = std::make_shared<ScanContext::SCManager>();
    trajectory_poses.reset(new pcl::PointCloud<PointXYZIRPYT>());
    extrinsic_imu2gnss.setIdentity();
}

Relocalization::~Relocalization()
{
}

void Relocalization::set_extrinsic(const V3D &transl, const M3D &rot)
{
  extrinsic_imu2gnss.setIdentity();
  extrinsic_imu2gnss.topLeftCorner(3, 3) = rot;
  extrinsic_imu2gnss.topRightCorner(3, 1) = transl;
}

bool Relocalization::match_seed(const char *source, const PointCloudType::Ptr &scan,
                                 const Eigen::Matrix4d &seed, const NdtMatcher::Options &options,
                                 Eigen::Matrix4d &result)
{
    if (!matcher || !scan || scan->empty() || !seed.allFinite())
        return false;
    Timer timer;
    const auto match = matcher->match(*scan, imu_from_lidar, seed, options);
    LOG_WARN("NDT %s: candidates=%d trials=%d confidence=%.4f accepted=%d time=%.2f ms",
             source, match.candidates, match.trials, match.confidence, int(match.accepted), timer.elapsedLast());
    if (!match.accepted)
        return false;

    result = match.pose;
    V3D pos, rpy;
    EigenMath::DecomposeAffineMatrix(result, pos, rpy);
    LOG_WARN("NDT pose = (%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)", pos.x(), pos.y(), pos.z(),
             RAD2DEG(rpy.x()), RAD2DEG(rpy.y()), RAD2DEG(rpy.z()));
    return true;
}

bool Relocalization::run_gnss_relocalization(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result, double time)
{
    Eigen::Matrix4d seed = Eigen::Matrix4d::Identity();
    bool has_heading;
    {
        std::lock_guard<std::mutex> lock(gnss_mutex);
        if (!have_gnss || !(std::abs(time - gnss_pose.timestamp) <= 0.5))
            return false;
        seed.topLeftCorner<3, 3>() = gnss_pose.gnss_quat.toRotationMatrix();
        seed.topRightCorner<3, 1>() = gnss_pose.gnss_position;
        has_heading = gnss_has_heading;
    }
    seed *= extrinsic_imu2gnss;
    if (!has_heading)
    {
        // NavSatFix supplies no attitude. Use gravity for tilt and search a full turn.
        std::lock_guard<std::mutex> lock(manual_mutex);
        seed.topLeftCorner<3, 3>() = EigenMath::RPY2Quaternion(V3D(imu_tilt.x(), imu_tilt.y(), 0)).toRotationMatrix();
    }
    return match_seed("gnss", scan, seed, {2., 2., has_heading ? 6. : 180.}, result);
}

bool Relocalization::run_bbs3d(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result)
{
    Eigen::Matrix4d rough_mat;
    pcl::PointCloud<pcl::PointXYZ>::Ptr bbs_input(new pcl::PointCloud<pcl::PointXYZ>());

    pcl::PointXYZ tmp;
    for (auto &point : scan->points)
    {
        auto norm = pcl::euclideanDistance(point, pcl::PointXYZ(0, 0, 0));
        if (norm < bbs3d.min_scan_range || norm > bbs3d.max_scan_range)
          continue;
        tmp.x = point.x;
        tmp.y = point.y;
        tmp.z = point.z;
        bbs_input->push_back(tmp);
    }

    if (bbs3d.src_leaf_size != 0.0f)
    {
        pcl::VoxelGrid<pcl::PointXYZ> filter;
        filter.setLeafSize(bbs3d.src_leaf_size, bbs3d.src_leaf_size, bbs3d.src_leaf_size);
        filter.setInputCloud(bbs_input);
        filter.filter(*bbs_input);
    }

    if (!bbs3d.run(bbs_input, rough_mat))
    {
        LOG_ERROR("bbs3d failed! Please move the vehicle to another position and try again.");
        return false;
    }

    // BBS3D returns T_map_lidar; only the final result is converted to T_map_imu.
    LOG_WARN("bbs3d success! refining lidar pose");
    result = rough_mat;
    return refine_bbs3d(scan, result);
}

bool Relocalization::run_scan_context(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result)
{
    PointCloudType::Ptr scanDS(new PointCloudType());
    pcl::PointCloud<SCPointType>::Ptr sc_input(new pcl::PointCloud<SCPointType>());
    voxel_filter.setLeafSize(0.5, 0.5, 0.5);
    voxel_filter.setInputCloud(scan);
    voxel_filter.filter(*scanDS);

    pcl::PointXYZI tmp;
    for (auto &point : scanDS->points)
    {
        tmp.x = point.x;
        tmp.y = point.y;
        tmp.z = point.z;
        sc_input->push_back(tmp);
    }
    auto sc_res = sc_manager->relocalize(*sc_input);
    if (sc_res.first < 0 || static_cast<size_t>(sc_res.first) >= trajectory_poses->size())
    {
        LOG_WARN("No Scan Context candidate: index=%d", sc_res.first);
        return false;
    }
    const auto &p = trajectory_poses->points[sc_res.first];
    const Eigen::Matrix4d map_from_lidar = EigenMath::CreateAffineMatrix(
        V3D(p.x, p.y, p.z), V3D(p.roll, p.pitch, p.yaw + sc_res.second));
    return match_seed("scan_context", scan, map_from_lidar * imu_from_lidar.inverse(),
                      {2., 2., 6.}, result);
}

bool Relocalization::recover_last_pose(FILE *file, const PointCloudType::Ptr &scan, Eigen::Matrix4d &result)
{
    // The saved pose is T_map_imu. Never overwrite the filter before validation.
    if (!file || prior_pose_inited || std::fseek(file, 0, SEEK_SET) != 0)
        return false;
    V3D pos;
    QD quat;
    int end = 0;
    const int fields = std::fscanf(file, "last_pose(xyz,rpy):( %lf %lf %lf %lf %lf %lf %lf )end!%n",
                                   &pos.x(), &pos.y(), &pos.z(), &quat.w(), &quat.x(), &quat.y(), &quat.z(), &end);
    if (fields != 7 || !end || !pos.allFinite() || !std::isfinite(quat.norm()) || quat.norm() < 1e-8)
    {
        LOG_WARN("Invalid last pose record; continuing normal initialization.");
        return false;
    }
    Eigen::Matrix4d seed = Eigen::Matrix4d::Identity();
    seed.topLeftCorner<3, 3>() = quat.normalized().toRotationMatrix();
    seed.topRightCorner<3, 1>() = pos;
    // Restart is a local verification, not a new search for a similar location.
    return match_seed("last_pose", scan, seed, {0., 0., 0.}, result);
}

bool Relocalization::run_manually_set(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result)
{
    std::lock_guard<std::mutex> lock(manual_mutex);
    if (!prior_pose_inited)
    {
        LOG_WARN("wait for the boot position to be manually set!");
        return false;
    }
    if (!have_imu_tilt)
    {
        LOG_WARN("Waiting for IMU gravity alignment before manual localization.");
        return false;
    }

    // R_I_L maps LiDAR vectors into the IMU frame. Gravity fixes the LiDAR
    // roll/pitch, but its heading must come from the RViz arrow.
    const M3D level_from_imu = EigenMath::RPY2RotationMatrix(V3D(imu_tilt.x(), imu_tilt.y(), 0.));
    const M3D level_from_lidar = level_from_imu * imu_from_lidar.topLeftCorner<3, 3>();
    const V3D lidar_rpy = EigenMath::RotationMatrix2RPY(level_from_lidar);
    // Rotate about map Z to replace only LiDAR yaw. NDT expects T_map_imu
    // and applies T_imu_lidar to the scan, including its translation, once.
    Eigen::Matrix4d seed = Eigen::Matrix4d::Identity();
    seed.topLeftCorner<3, 3>() = Eigen::AngleAxisd(manual_yaw - lidar_rpy.z(), V3D::UnitZ()) * level_from_imu;
    seed.topRightCorner<3, 1>() = manual_position;
    LOG_INFO("Manual LiDAR seed RPY (deg) = (%.6f,%.6f,%.6f)",
             RAD2DEG(lidar_rpy.x()), RAD2DEG(lidar_rpy.y()), RAD2DEG(manual_yaw));
    if (!match_seed("manual", scan, seed, manual_options, result))
        return false;
    prior_pose_inited = false;
    return true;
}

bool Relocalization::run(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result, const double &lidar_beg_time)
{
    if (!scan || scan->empty()) return false;
    const bool manual_request = algorithm_type == "manually_set" && prior_pose_inited;
    bool success = !manual_request && run_gnss_relocalization(scan, result, lidar_beg_time);
    if (!success && algorithm_type == "bbs3d")
        success = run_bbs3d(scan, result);
    if (!success && algorithm_type == "scan_context")
        success = run_scan_context(scan, result);
    if (!success)
        success = run_manually_set(scan, result);
    if (!success)
    {
        LOG_ERROR("relocalization failed!");
        return false;
    }
    LOG_WARN("relocalization successfully!");
    return true;
}

bool Relocalization::load_keyframe_descriptor(const std::string &path)
{
    if (!fs::exists(path))
        return false;

    int scd_file_count = 0, num_digits = 0;
    scd_file_count = FileOperation::getFilesNumByExtension(path, ".scd");

    if (scd_file_count <= 0 || static_cast<size_t>(scd_file_count) != trajectory_poses->size())
        return false;

    num_digits = FileOperation::getOneFilenameByExtension(path, ".scd").length() - std::string(".scd").length();

    sc_manager->loadPriorSCD(path, num_digits, trajectory_poses->size());
    return true;
}

bool Relocalization::load_prior_map(const PointCloudType::Ptr &global_map)
{
    try
    {
        manual_options.validate();
        if (!std::isfinite(manual_initial_z))
            throw std::invalid_argument("Invalid manual initial height");
        matcher = std::make_unique<NdtMatcher>(*global_map, ndt_min_confidence);
    }
    catch (const std::invalid_argument &e)
    {
        LOG_ERROR("Invalid localization parameters: %s", e.what());
        return false;
    }
    LOG_INFO("NDT manual: X +/-%.2f m, Y +/-%.2f m, yaw +/-%.2f deg, Z=%.2f m, shared confidence > %.2f",
             manual_options.search_x, manual_options.search_y, manual_options.search_yaw_deg,
             manual_initial_z, ndt_min_confidence);
    if (algorithm_type != "bbs3d") return true;

    ndt.setInputTarget(global_map);
    ndt.setMaximumIterations(150);
    ndt.setTransformationEpsilon(teps);
    ndt.setStepSize(step_size);
    ndt.setResolution(resolution);

    if (use_gicp)
    {
        gicp.setInputTarget(global_map);
        gicp.setMaximumIterations(150);
        gicp.setMaxCorrespondenceDistance(search_radius);
        gicp.setTransformationEpsilon(teps);
        gicp.setEuclideanFitnessEpsilon(feps);
    }
    return true;
}

bool Relocalization::refine_bbs3d(const PointCloudType::Ptr &scan, Eigen::Matrix4d &result)
{
    Timer timer;
    PointCloudType::Ptr filter(new PointCloudType());
    for (auto &point : scan->points)
        if (pointDistanceSquare(point) < filter_range * filter_range)
            filter->push_back(point);

    voxel_filter.setLeafSize(gicp_downsample, gicp_downsample, gicp_downsample);
    voxel_filter.setInputCloud(filter);
    voxel_filter.filter(*filter);

    PointCloudType::Ptr aligned(new PointCloudType());
    ndt.setInputSource(filter);
    ndt.align(*aligned, result.cast<float>());

    if (!ndt.hasConverged())
    {
        LOG_ERROR("NDT not converge!");
        return false;
    }
    else if (ndt.getFitnessScore() > fitness_score)
    {
        LOG_ERROR("failed! NDT fitness_score = %f.", ndt.getFitnessScore());
        return false;
    }
    if (ndt.getFitnessScore() < 0.1)
    {
        LOG_WARN("NDT fitness_score = %f.", ndt.getFitnessScore());
    }
    else
    {
        LOG_ERROR("NDT fitness_score = %f.", ndt.getFitnessScore());
    }

    result = ndt.getFinalTransformation().cast<double>();
    result *= imu_from_lidar.inverse();

    Eigen::Vector3d pos, euler;
    EigenMath::DecomposeAffineMatrix(result, pos, euler);
    LOG_WARN("ndt pose = (%.2lf,%.2lf,%.2lf,%.2lf,%.2lf,%.2lf), ndt_time = %.2lf ms, ndt_iters = %d",
             pos(0), pos(1), pos(2), RAD2DEG(euler(0)), RAD2DEG(euler(1)), RAD2DEG(euler(2)), timer.elapsedLast(), ndt.getFinalNumIteration());

    if (use_gicp)
    {
        gicp.setInputSource(filter);
        gicp.align(*aligned, ndt.getFinalTransformation());

        if (!gicp.hasConverged())
        {
            LOG_ERROR("GICP not converge!");
            return false;
        }
        else if (gicp.getFitnessScore() > fitness_score)
        {
            LOG_ERROR("failed! GICP fitness_score = %f.", gicp.getFitnessScore());
            return false;
        }
        if (gicp.getFitnessScore() < 0.1)
        {
            LOG_WARN("GICP fitness_score = %f.", gicp.getFitnessScore());
        }
        else
        {
            LOG_ERROR("GICP fitness_score = %f.", gicp.getFitnessScore());
        }

        result = gicp.getFinalTransformation().cast<double>();
        result *= imu_from_lidar.inverse();

        EigenMath::DecomposeAffineMatrix(result, pos, euler);
        LOG_WARN("gicp pose = (%.2lf,%.2lf,%.2lf,%.2lf,%.2lf,%.2lf), gicp_time = %.2lf ms",
                 pos(0), pos(1), pos(2), RAD2DEG(euler(0)), RAD2DEG(euler(1)), RAD2DEG(euler(2)), timer.elapsedLast());
    }
    return true;
}

void Relocalization::set_init_pose(const V3D &position, double lidar_yaw)
{
    std::lock_guard<std::mutex> lock(manual_mutex);
    manual_position = position;
    if (manual_position.z() == 0.0) manual_position.z() = manual_initial_z;
    manual_yaw = lidar_yaw;
    LOG_WARN("set_init_pose = (%.2lf,%.2lf,%.2lf), LiDAR yaw = %.2lf deg", manual_position.x(),
             manual_position.y(), manual_position.z(), RAD2DEG(manual_yaw));
    prior_pose_inited = true;
}

void Relocalization::set_ndt_param(const double &_step_size, const double &_resolution)
{
    step_size = _step_size;
    resolution = _resolution;
}

void Relocalization::set_gicp_param(bool _use_gicp, const double &_filter_range, const double &gicp_ds, const double &search_radi, const double &tep, const double &fep, const double &fit_score)
{
    use_gicp = _use_gicp;
    filter_range = _filter_range;
    gicp_downsample = gicp_ds;
    search_radius = search_radi;
    teps = tep;
    feps = fep;
    fitness_score = fit_score;
}

void Relocalization::add_keyframe_descriptor(const PointCloudType::Ptr thiskeyframe, const std::string &path)
{
    PointCloudType::Ptr thiskeyframeDS(new PointCloudType());
    pcl::PointCloud<SCPointType>::Ptr sc_input(new pcl::PointCloud<SCPointType>());
    voxel_filter.setLeafSize(0.5, 0.5, 0.5);
    voxel_filter.setInputCloud(thiskeyframe);
    voxel_filter.filter(*thiskeyframeDS);

    pcl::PointXYZI tmp;
    for (auto &point : thiskeyframeDS->points)
    {
        tmp.x = point.x;
        tmp.y = point.y;
        tmp.z = point.z;
        sc_input->push_back(tmp);
    }
    sc_manager->makeAndSaveScancontextAndKeys(*sc_input);

    if (path.compare("") != 0)
        sc_manager->saveCurrentSCD(path);
}
