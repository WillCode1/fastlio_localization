#include <ros/ros.h>
#include "global_localization/bbs3d/cpu_bbs3d/bbs3d.hpp"
#include "global_localization/bbs3d/pointcloud_iof/pcd_loader_without_pcl.hpp"

#include <algorithm>
#include <vector>
#include <memory>
#include <string>

int main(int argc, char** argv) {
  ros::init(argc, argv, "fastlio_localization");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");  // 私有命名空间，读取 launch 里 <node> 下的参数

  std::string target_pcd_folder;
  double min_level_res = 0.5;
  int max_level = 0;

  // ROS1 参数在 getParam 时给默认值
  pnh.param<std::string>("map_path", target_pcd_folder, std::string(""));
  pnh.param<double>("min_level_res", min_level_res, 0.5);
  pnh.param<int>("max_level", max_level, 0);

  if (target_pcd_folder.empty()) {
    ROS_ERROR("target_pcd_folder cannot be empty");
    ros::shutdown();
    return 1;
  }

  ROS_INFO("Loading target PCDs from: %s", target_pcd_folder.c_str());

  std::vector<Eigen::Vector3f> tar_points;
  float voxel_filter_width = 0.0f;
  if (!pciof::load_tar_points<float>(target_pcd_folder, voxel_filter_width, tar_points)) {
    ROS_ERROR("Failed to load target PCD files");
    ros::shutdown();
    return 1;
  }

  std::vector<Eigen::Vector3d> tar_points_d;
  tar_points_d.resize(tar_points.size());
  std::transform(tar_points.begin(), tar_points.end(), tar_points_d.begin(),
                 [](const Eigen::Vector3f& p) { return p.cast<double>(); });

  ROS_INFO("Creating hierarchical voxel map...");
  auto bbs3d_ptr = std::make_unique<cpu::BBS3D>();
  bbs3d_ptr->set_tar_points(tar_points_d, min_level_res, max_level);

  ROS_INFO("Saving voxel maps...");
  bbs3d_ptr->save_voxel_params(target_pcd_folder);
  bbs3d_ptr->save_voxelmaps_pcd(target_pcd_folder);

  ros::shutdown();
  return 0;
}
