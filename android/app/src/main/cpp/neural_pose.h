/// @file
/// Relative camera motion from neural correspondences and aligned depth.

#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace pocket {

inline constexpr int neural_width = 384;
inline constexpr int neural_height = 288;

/// Rigid transform from reference camera coordinates into the current camera, with metric
/// translation and the number of PnP inliers.
struct RelativePose {
    cv::Matx44d current_from_reference;
    int inliers;
};

/// Estimates camera motion from reference depth and matched model pixels.
///
/// Each match contains reference x, y followed by current x, y at 384×288. Intrinsics and aligned
/// Z16 images use the original resolution. Divide raw depth by depth_factor to get metres. max_depth
/// is in metres.
///
/// Returns std::nullopt when the pose lacks geometric support or fails the current-depth consistency
/// check.
std::optional<RelativePose> estimate_neural_pose(
    const std::vector<float>& matches, const cv::Mat& reference_depth, const cv::Mat& current_depth,
    const cv::Mat& intrinsics, const cv::Mat& distortion, double depth_factor, double max_depth);

} // namespace pocket
