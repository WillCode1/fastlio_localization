#pragma once
#include <omp.h>
#include <math.h>
#include <thread>
#include <atomic>
#include "ikd-Tree/ikd_Tree.h"
#include "frontend/FastlioOdometry.hpp"
#include "frontend/PointlioOdometry.hpp"
#include "system/Header.h"
#include "Relocalization.hpp"
#include "utility/Pcd2Pgm.hpp"

class System
{
public:
    System()
    {
        relocalization = make_shared<Relocalization>();

        feats_undistort.reset(new PointCloudType());
        global_map.reset(new PointCloudType());
    }

    ~System()
    {
        if (relocalization_thread.joinable())
            relocalization_thread.join();
    }

    void init_system_mode()
    {
        frontend->detect_range = frontend->lidar->detect_range;
        frontend->init_estimator();

        /*** init localization mode ***/
        if (access(globalmap_path.c_str(), F_OK) != 0)
        {
            LOG_ERROR("File not exist! Please check the \"globalmap_path\".");
            std::exit(100);
        }

        Timer timer;
        pcl::io::loadPCDFile(globalmap_path, *global_map);
        if (global_map->points.size() < 5000)
        {
            LOG_WARN("Too few point clouds! Please check the map file.");
            // std::exit(100);
        }
        LOG_WARN("Load pcd successfully! There are %lu points in map. Cost time %fms.", global_map->points.size(), timer.elapsedLast());

        if (!relocalization->load_prior_map(global_map))
        {
            std::exit(100);
        }

        // Only Scan Context needs a map pose for each descriptor index.
        if (relocalization->algorithm_type == "scan_context")
        {
            auto &poses = *relocalization->trajectory_poses;
            if (access(trajectory_path.c_str(), R_OK) != 0 ||
                pcl::io::loadPCDFile(trajectory_path, poses) != 0 || poses.size() < 10 ||
                !relocalization->load_keyframe_descriptor(scd_path))
            {
                LOG_WARN("Scan Context needs matching trajectory poses and descriptors; falling back to manually_set.");
                relocalization->algorithm_type = "manually_set";
            }
            else
            {
                LOG_INFO("Loaded %lu Scan Context keyframes.", poses.size());
            }
        }

#if 0
        p2p = make_shared<Pcd2Pgm>(0.05, map_path + "/map");
        p2p->convert_from_pgm();
#endif

        /*** initialize the map kdtree ***/
        frontend->init_global_map(global_map);
        LOG_INFO("Localization map ready");
    }

    bool run()
    {
        if (!frontend->run(feats_undistort))
        {
            system_state_vaild = false;
            return system_state_vaild;
        }
        else if (feats_undistort->empty() || (feats_undistort == NULL))
        {
            return false;
        }

        if (check_state_nan(frontend->get_state()))
        {
            system_state_vaild = false;
            return system_state_vaild;
        }

        system_state_vaild = true;
        return system_state_vaild;
    }

    bool run_relocalization(PointCloudType::Ptr scan, const double &lidar_beg_time)
    {
        run_relocalization_thread = true;
        if (!system_state_vaild)
        {
            Eigen::Matrix4d imu_pose;
            if (relocalization->run(scan, imu_pose, lidar_beg_time))
            {
                frontend->reset_state(imu_pose);
                system_state_vaild = true;
            }
        }
        run_relocalization_thread = false;
        return system_state_vaild;
    }

public:
    std::atomic<bool> system_state_vaild{false}; // true: system ok
    std::atomic<bool> run_relocalization_thread{false};
    std::thread relocalization_thread;

    /*** module ***/
    shared_ptr<FastlioOdometry> frontend;
    shared_ptr<Relocalization> relocalization;
    shared_ptr<Pcd2Pgm> p2p;

    /*** keyframe config ***/
    PointCloudType::Ptr feats_undistort;
    PointCloudType::Ptr global_map;

    /*** global map maintain ***/
    string map_path;
    string globalmap_path = PCD_FILE_DIR("globalmap.pcd");
    string trajectory_path = PCD_FILE_DIR("trajectory.pcd");
    string scd_path = PCD_FILE_DIR("scancontext/");
};
