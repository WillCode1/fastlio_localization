#include "global_localization/ndt_matcher.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <omp.h>
#include <pcl/common/transforms.h>
#include <pcl/registration/ndt.h>
#include "global_localization/pclomp/voxel_grid_covariance_omp_impl.hpp"
#include "global_localization/pclomp/ndt_omp_impl.hpp"

namespace {
using Vec3d = Eigen::Vector3d;
using XYZCloud = pcl::PointCloud<pcl::PointXYZ>;
constexpr double kXYStep = 0.5, kVoxel = kXYStep / 2, kDeg = M_PI / 180.;
struct Candidate { int x, y, yaw, score; };
}

void NdtMatcher::Options::validate() const
{
    const auto valid = [](double m) { return m >= 0 && m <= 20 && std::fmod(m, kXYStep) == 0; };
    if (!valid(search_x) || !valid(search_y) || !(search_yaw_deg >= 0 && search_yaw_deg <= 180))
        throw std::invalid_argument("NDT search X/Y: 0..20 m in 0.5 m increments; yaw (deg): 0..180");
}

struct NdtMatcher::Impl
{
    XYZCloud::Ptr map{new XYZCloud};
    pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ> ndt;
    // The lookup table depends on its origin and padded width, not yaw.
    int grid_width = 0;
    std::vector<unsigned char> seed_grid_;
    Vec3d grid_origin = Vec3d::Zero();
    std::vector<Candidate> search(const XYZCloud::Ptr &input, const Eigen::Isometry3d &pose,
                                  int x_steps, int y_steps, int yaw_steps, double yaw_step, int &total);
};

NdtMatcher::NdtMatcher(const Cloud &map, double min_confidence)
    : min_confidence_(min_confidence), impl_(new Impl)
{
    if (!std::isfinite(min_confidence) || min_confidence < 0)
        throw std::invalid_argument("NDT minimum confidence must be finite and non-negative");
    auto &m = *impl_;
    m.map->reserve(map.size());
    for (const auto &p : map)
        if (p.getVector3fMap().allFinite()) m.map->push_back(pcl::PointXYZ(p.x, p.y, p.z));
    m.ndt.setResolution(1.0);
    m.ndt.setNeighborhoodSearchMethod(pclomp::DIRECT7);
    m.ndt.setStepSize(0.1);
    m.ndt.setMaximumIterations(25);
    m.ndt.setNumThreads(4);
    m.ndt.AddTarget(m.map);
    m.ndt.ComputeTargetGrids();
}

NdtMatcher::~NdtMatcher() = default;

// Coarse initial pose search. XY offsets are integer voxel
// shifts; each yaw can reuse the same rotated scan for every translation.
std::vector<Candidate> NdtMatcher::Impl::search(const XYZCloud::Ptr &input,
                                                    const Eigen::Isometry3d &pose,
                                                    int x_steps, int y_steps, int yaw_steps,
                                                    double yaw_step, int &total)
{
    if (!x_steps && !y_steps && !yaw_steps) {
        total = 1;
        return {{0, 0, 0, 0}};
    }
    constexpr int radius = 120;  // 30 m local scan radius
    constexpr int height = 40;   // +/-10 m relative to the selected floor
    const int half = radius + 2 * std::max(x_steps, y_steps) + 2;
    const int width = 2 * half + 1;
    const int plane = width * width;
    const int center = height * plane + half * width + half;
    const auto index = [=](const Vec3d& v) {
        return center + std::lround(v.x() / kVoxel) + width * std::lround(v.y() / kVoxel) +
               plane * std::lround(v.z() / kVoxel);
    };
    // Reuse the field only for retries at the same map position and floor.
    if (grid_width != width || grid_origin != pose.translation()) {
        grid_width = width;
        grid_origin = pose.translation();
        seed_grid_.assign(plane * (2 * height + 1), 0);
        for (const auto& p : *map) {
            const Vec3d v = p.getVector3fMap().cast<double>() - pose.translation();
            if (!v.allFinite() || v.head<2>().cwiseAbs().maxCoeff() > (half - 1) * kVoxel ||
                std::abs(v.z()) > (height - 1) * kVoxel) continue;
            const int cell = index(v);
            if (seed_grid_[cell] == 4) continue;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        auto& value = seed_grid_[cell + dx + width * dy + plane * dz];
                        value = std::max<int>(value, 4 - dx*dx - dy*dy - dz*dz);
                    }
                }
            }
        }
    }

    std::vector<Vec3d> scan;
    const Eigen::Matrix3d rotation = pose.linear();
    const size_t stride = (input->size() + 1023) / 1024;
    for (size_t i = 0; i < input->size(); i += stride) {
        const Vec3d v = rotation * input->at(i).getVector3fMap().cast<double>();
        // A circular crop keeps the same points for all yaws, including the endpoints.
        if (v.head<2>().norm() <= radius * kVoxel && std::abs(v.z()) <= height * kVoxel) scan.push_back(v);
    }
    if (scan.empty()) return {};

    const int count = (2*x_steps+1) * (2*y_steps+1);
    total = count * (2*yaw_steps+1);
    std::vector<Candidate> candidates(total);
    #pragma omp parallel for num_threads(4)
    for (int a = -yaw_steps; a <= yaw_steps; ++a) {
        const Eigen::AngleAxisd turn(a * yaw_step, Vec3d::UnitZ());
        std::vector<int> cells;
        cells.reserve(scan.size());
        for (const auto& v : scan) cells.push_back(index(turn * v));
        int k = (a + yaw_steps) * count;
        for (int y = -y_steps; y <= y_steps; ++y) {
            for (int x = -x_steps; x <= x_steps; ++x) {
                const int shift = 2 * (x + width * y);
                int score = 0;
                for (int cell : cells) score += seed_grid_[cell + shift];
                candidates[k++] = {x, y, a, score};
            }
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });
    // Always keep the original seed. Suppress near-duplicates before fine NDT.
    std::vector<Candidate> shortlist{{0, 0, 0, 0}};
    for (const auto& c : candidates) {
        if (shortlist.size() == 5 || c.score == 0) break;
        const bool nearby = std::any_of(shortlist.begin(), shortlist.end(), [&](const Candidate& other) {
            return std::abs(c.x - other.x) <= 1 && std::abs(c.y - other.y) <= 1 &&
                   std::abs(c.yaw - other.yaw) * yaw_step < 5 * kDeg;
        });
        if (!nearby) shortlist.push_back(c);
    }
    return shortlist;
}

NdtMatcher::Result NdtMatcher::match(const Cloud &scan, const Eigen::Matrix4d &imu_from_lidar,
                                                 const Eigen::Matrix4d &seed, const Options &options)
{
    options.validate();
    Result result;
    auto &m = *impl_;
    if (m.map->empty() || !seed.allFinite() || !imu_from_lidar.allFinite()) return result;
    XYZCloud::Ptr input(new XYZCloud);
    input->reserve(scan.size() / 3 + 1);
    const Eigen::Isometry3f extrinsic(imu_from_lidar.cast<float>());
    for (size_t i = 0; i < scan.size(); i += 3) {
        const Eigen::Vector3f p = extrinsic * scan[i].getVector3fMap();
        if (p.allFinite()) input->push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
    }
    if (input->empty()) return result;
    const int yaw_steps = static_cast<int>(std::ceil(options.search_yaw_deg / 2.));
    const double yaw_step = options.search_yaw_deg * kDeg / std::max(1, yaw_steps);
    const auto shortlist = m.search(input, Eigen::Isometry3d(seed),
                                    static_cast<int>(options.search_x / kXYStep),
                                    static_cast<int>(options.search_y / kXYStep),
                                    yaw_steps, yaw_step, result.candidates);
    XYZCloud output;
    m.ndt.setInputSource(input);
    for (const auto &c : shortlist) {
        Eigen::Isometry3d trial(seed);
        trial.linear() = Eigen::AngleAxisd(c.yaw * yaw_step, Vec3d::UnitZ()) * seed.topLeftCorner<3, 3>();
        trial.translation() += Vec3d(c.x * kXYStep, c.y * kXYStep, 0.);
        ++result.trials;
        m.ndt.align(output, trial.matrix().cast<float>());
        const auto trans = m.ndt.getFinalTransformation();
        const double score = m.ndt.getTransformationProbability();
        if (!m.ndt.hasConverged() || !trans.allFinite() || !std::isfinite(score) || score <= result.confidence)
            continue;
        result.confidence = score;
        result.pose = trans.cast<double>();
        result.pose.topLeftCorner<3, 3>() = Eigen::Quaterniond(result.pose.topLeftCorner<3, 3>()).normalized().toRotationMatrix();
    }
    result.accepted = result.confidence > min_confidence_;
    return result;
}
