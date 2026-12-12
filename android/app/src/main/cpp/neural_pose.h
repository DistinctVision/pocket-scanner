#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace pocket {

inline constexpr int neural_width = 384;
inline constexpr int neural_height = 288;

struct RelativePose {
    cv::Matx44d current_from_reference;
    int inliers;
};

// Each correspondence is (reference x, reference y, current x, current y)
// in model pixels. Depth and calibration refer to the full aligned RGB-D frame.
std::optional<RelativePose> estimate_neural_pose(
    const std::vector<float>& matches, const cv::Mat& reference_depth, const cv::Mat& current_depth,
    const cv::Mat& intrinsics, const cv::Mat& distortion, double depth_factor, double max_depth);

} // namespace pocket
