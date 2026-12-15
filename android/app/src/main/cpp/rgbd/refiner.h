#pragma once

#include <Eigen/Geometry>
#include <functional>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace rgbd {

using Point = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;
using Progress = std::function<void(int, int, int)>;
using Extract = std::function<std::vector<float>(const cv::Mat&)>;

struct Camera {
    double fx, fy, cx, cy;
    Point lift(double x, double y, double z) const { return {(x - cx) * z / fx, (y - cy) * z / fy, z}; }
};

struct Features {
    std::vector<Point> points;
    cv::Mat descriptors;
};

struct Frame {
    Pose pose;
    Camera camera;
    Features xfeat, sift;
    cv::Mat gray, depth;  // Half resolution, 8-bit luma and 16-bit millimeters.
};

using Match = std::pair<Point, Point>;
struct Edge {
    int i, j;
    std::vector<Match> matches;
};

struct Result {
    std::vector<Pose> poses;
    int pairs = 0, distant = 0, checked = 0;
    double before = 0, after = 0;
};

Frame prepare(const Pose& pose, Camera camera, const cv::Mat& luma, const cv::Mat& z16, double depthScale,
              const Extract& extract);
std::vector<Edge> matchFrames(std::vector<Frame>& frames, bool loops, const Progress& progress);
Result solve(const std::vector<Frame>& frames, const std::vector<Edge>& edges, const Progress& progress);

}  // namespace rgbd
