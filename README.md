## Related Works and Extended Application

1. [fast_lio_sam](https://github.com/WillCode1/fast_lio_sam): fastlio + gtsam + map update(uncompleted).
2. [fastlio_localization](https://github.com/WillCode1/fastlio_localization): fastlio_localization + Scan Context + NDT.

## Relocalization

Manual clicks, GNSS fixes, Scan Context candidates and restart poses share an
NDT matcher. It returns a map-frame IMU pose only after NDT converges
and its confidence exceeds `ndt_min_confidence` (default 1.8) for all four
pose sources. The independent `bbs3d` global
search retains its PCL NDT/GICP refinement and fitness thresholds.

| Initial pose | XY and yaw search radii |
| --- | --- |
| RViz `/initialpose` | `manual_search_x`, `manual_search_y`, `manual_search_yaw_deg` (5 m, 5 m, 60°) |
| GNSS | 2 m per axis, 6° with heading or 180° without |
| Scan Context | 2 m per axis, 6° |
| Last pose | Single local NDT alignment, no grid search |

Use the `relocalization_cfg/` prefix for these parameters in ROS 1. For a 2D
click with zero Z, set `manual_initial_z` to the IMU height in the map frame.
The RViz arrow specifies LiDAR yaw. Manual initialization uses the current
scan's IMU gravity alignment and the LiDAR-to-IMU rotation `extrinsic_R`
for LiDAR roll and pitch, ignoring roll and pitch in `/initialpose`. The
clicked position remains the IMU position in the map. NDT refines all six
pose components.

Only Scan Context requires `trajectory.pcd` and matching descriptors in
`scancontext/`; missing data falls back to manual initialization. ROS 2
`NavSatFix` needs the map's `utm_origin_zone`, `utm_origin_east`,
`utm_origin_north` and `utm_origin_up`; ROS 1 uses `official/lla`. GNSS and
LiDAR timestamps must be within 0.5 s of each other.

## Related papers

[FAST-LIO2: Fast Direct LiDAR-inertial Odometry](doc/Fast_LIO_2.pdf)

[FAST-LIO: A Fast, Robust LiDAR-inertial Odometry Package by Tightly-Coupled Iterated Kalman Filter](https://arxiv.org/abs/2010.08196)

## Build and run
### 1. Prerequisites
#### 1.1 **Ubuntu** and **ROS**
**Ubuntu >= 16.04**

For **Ubuntu 18.04 or higher**, the **default** PCL and Eigen is enough for FAST-LIO to work normally.

ROS    >= Melodic. [ROS Installation](http://wiki.ros.org/ROS/Installation)

#### 1.2. **PCL && Eigen**
PCL    >= 1.8,   Follow [PCL Installation](http://www.pointclouds.org/downloads/linux.html).

Eigen  >= 3.3.4, Follow [Eigen Installation](http://eigen.tuxfamily.org/index.php?title=Main_Page).

#### 1.3. **livox_ros_driver**
Follow [livox_ros_driver Installation](https://github.com/Livox-SDK/livox_ros_driver).

*Remarks:*
- Since the FAST-LIO must support Livox serials LiDAR firstly, so the **livox_ros_driver** must be installed and **sourced** before run any FAST-LIO luanch file.
- How to source? The easiest way is add the line ``` source $Licox_ros_driver_dir$/devel/setup.bash ``` to the end of file ``` ~/.bashrc ```, where ``` $Licox_ros_driver_dir$ ``` is the directory of the livox ros driver workspace (should be the ``` ws_livox ``` directory if you completely followed the livox official document).

### 2. Rosbag Example

Run:
```
roslaunch fastlio_localization run.launch
rosbag play YOUR_DOWNLOADED.bag
```
