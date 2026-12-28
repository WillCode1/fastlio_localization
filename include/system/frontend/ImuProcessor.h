#pragma once
#include <cmath>
#include <deque>
#include <mutex>
#include <thread>
#include <Eigen/Eigen>
#include <pcl/common/io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/transforms.h>
#include "use-ikfom.h"
#include "../DataDef.h"

/// *************Preconfiguration

#define MAX_INI_COUNT (10)
// #define MAX_INI_COUNT (100)

/// *************IMU Process and undistortion
class ImuProcessor
{
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ImuProcessor();
  ~ImuProcessor();

  void Reset();
  void reset_integration_history();
  static bool valid_dt(double dt) { return std::isfinite(dt) && dt > 0.0 && dt <= 0.05; }
  void set_imu_cov(const Eigen::Matrix<double, 12, 12> &imu_cov);
  void Process(const MeasureCollection &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudType::Ptr pcl_un_);
  void Process(const MeasureCollection &meas, PointCloudType::Ptr pcl_un_, bool imu_en);
  void get_imu_init_rot(const V3D &preset_gravity, const V3D &meas_gravity, QD &rot_init);
  bool lidar_gravity_align(const MeasureCollection &meas, const V3D &preset_gravity, QD &rot_init);

  V3D cov_acc;
  V3D cov_gyr;

  bool imu_need_init_ = true;
  bool gravity_align_ = false;

  V3D mean_acc;
  V3D mean_gyr;
  int imu_rate = 200;
  vector<double> imu_meas_check;

private:
  void IMU_init(const MeasureCollection &meas, int &N);
  void UndistortPcl(const MeasureCollection &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudType &pcl_in_out);

  ImuData::Ptr last_imu_;
  vector<ImuState> imu_states;
  V3D angvel_last;
  V3D acc_s_last;

  Eigen::Matrix<double, 12, 12> Q;

  double last_lidar_end_time_ = 0;
  int init_iter_num = 1;
  bool b_first_frame_ = true;
};
