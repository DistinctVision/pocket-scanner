/// @file
/// Offline RGB-D matching and joint pose refinement in insertion order.

#pragma once

#include <Eigen/Geometry>
#include <functional>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace rgbd {

/// Three-dimensional point in metres.
using Point = Eigen::Vector3d;
/// Rigid transform. Frame poses map camera coordinates to world coordinates.
using Pose = Eigen::Isometry3d;
/// Synchronous progress callback receiving stage, position and total. Matching uses stage 0 and
/// optimization uses stage 1. Throwing aborts the operation.
using Progress = std::function<void(int, int, int)>;
/// XFeat callback on a 384×288 grayscale image. Return all XY pairs followed by all 64-float
/// descriptors, or an empty vector to use RootSIFT alone.
using Extract = std::function<std::vector<float>(const cv::Mat&)>;

/// Pinhole calibration in full-resolution pixels.
struct Camera {
    double fx, fy, cx, cy;
    /// Back-projects a pixel at axial depth z in metres into camera coordinates.
    Point lift(double x, double y, double z) const { return {(x - cx) * z / fx, (y - cy) * z / fy, z}; }
};

/// Metric camera points paired by row with their descriptor matrix.
struct Features {
    std::vector<Point> points;
    cv::Mat descriptors;
};

/// One prepared keyframe. Calibration remains at full resolution while the dense solver uses reduced
/// images.
struct Frame {
    Pose pose;
    Camera camera;
    Features xfeat, sift;
    cv::Mat gray, depth;  // Half resolution, 8-bit luma and 16-bit millimeters.
};

/// Corresponding points in the local coordinate systems of the two cameras.
using Match = std::pair<Point, Point>;
/// Verified correspondences between frame indices i and j in insertion order.
struct Edge {
    int i, j;
    std::vector<Match> matches;
};

/// Optimized poses in input order. pairs counts fit edges, distant counts those separated by at
/// least 20 frames and checked counts held-out edges. before and after are median 3D errors in
/// metres on the held-out set, or the fit set when checked is zero.
struct Result {
    std::vector<Pose> poses;
    int pairs = 0, distant = 0, checked = 0;
    double before = 0, after = 0;
};

/// Extracts depth-supported features and retains half-resolution luma and depth. The input images
/// must be aligned with the supplied calibration. depthScale is raw Z16 units per metre.
Frame prepare(const Pose& pose, Camera camera, const cv::Mat& luma, const cv::Mat& z16, double depthScale,
              const Extract& extract);
/// Verifies nearby frame pairs and optionally searches for loop closures. Releases both feature sets
/// in every frame on completion, retaining the images for solve().
std::vector<Edge> matchFrames(std::vector<Frame>& frames, bool loops, const Progress& progress);
/// Optimizes a copy of the input poses with the first camera fixed. Holds out whole edges when
/// possible. Throws on insufficient constraints, solver failure or an increase in median error
/// beyond tolerance.
Result solve(const std::vector<Frame>& frames, const std::vector<Edge>& edges, const Progress& progress);

}  // namespace rgbd
