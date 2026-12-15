#include "neural_pose.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace pocket {
namespace {

constexpr int min_inliers = 20;

/// Maps model pixel centers back to the original camera grid.
cv::Point2f full_resolution(float x, float y, cv::Size size) {
    return {(x + 0.5f) * size.width / neural_width - 0.5f,
            (y + 0.5f) * size.height / neural_height - 0.5f};
}

bool in_image(cv::Point2f point, cv::Size size) {
    return point.x >= 0 && point.x < size.width && point.y >= 0 && point.y < size.height;
}

/// Returns median axial depth in metres, or zero for a missing center, a discontinuity or
/// insufficient support in the 3×3 neighborhood.
double sample_depth(const cv::Mat& depth, cv::Point2f point, double factor, double max_depth) {
    const int x = cvRound(point.x);
    const int y = cvRound(point.y);
    if (x < 1 || x >= depth.cols - 1 || y < 1 || y >= depth.rows - 1) return 0;
    const double center = depth.at<uint16_t>(y, x) / factor;
    if (center <= 0 || center > max_depth) return 0;

    // Reject depth discontinuities at silhouettes and isolated invalid samples.
    std::array<double, 9> neighbors;
    int count = 0;
    const double tolerance = std::max(0.03, center * 0.03);
    for (int row = y - 1; row <= y + 1; ++row) {
        for (int col = x - 1; col <= x + 1; ++col) {
            const double meters = depth.at<uint16_t>(row, col) / factor;
            if (meters > 0 && meters <= max_depth) {
                if (std::abs(meters - center) > tolerance) return 0;
                neighbors[count++] = meters;
            }
        }
    }
    if (count < 5) return 0;
    std::nth_element(neighbors.begin(), neighbors.begin() + count / 2, neighbors.begin() + count);
    return neighbors[count / 2];
}

} // namespace

std::optional<RelativePose> estimate_neural_pose(
    const std::vector<float>& matches, const cv::Mat& reference_depth, const cv::Mat& current_depth,
    const cv::Mat& intrinsics, const cv::Mat& distortion, double depth_factor, double max_depth) {
    if (matches.size() % 4 != 0 || matches.size() < min_inliers * 4 ||
        !std::isfinite(depth_factor) || depth_factor <= 0 || !std::isfinite(max_depth) || max_depth <= 0) {
        return std::nullopt;
    }
    std::vector<cv::Point2f> reference_pixels;
    std::vector<cv::Point2f> current_pixels;
    std::vector<double> reference_meters;
    for (size_t i = 0; i < matches.size(); i += 4) {
        const auto reference = full_resolution(matches[i], matches[i + 1], reference_depth.size());
        const auto current = full_resolution(matches[i + 2], matches[i + 3], current_depth.size());
        if (!in_image(reference, reference_depth.size()) || !in_image(current, current_depth.size())) continue;
        const double meters = sample_depth(reference_depth, reference, depth_factor, max_depth);
        if (meters <= 0) continue;
        reference_pixels.push_back(reference);
        current_pixels.push_back(current);
        reference_meters.push_back(meters);
    }
    if (reference_pixels.size() < min_inliers) return std::nullopt;

    std::vector<cv::Point2f> rays;
    cv::undistortPoints(reference_pixels, rays, intrinsics, distortion);
    std::vector<cv::Point3f> object_points;
    object_points.reserve(rays.size());
    for (size_t i = 0; i < rays.size(); ++i) {
        const float meters = static_cast<float>(reference_meters[i]);
        object_points.emplace_back(rays[i].x * meters, rays[i].y * meters, meters);
    }

    cv::Vec3d rvec, translation;
    std::vector<int> inliers;
    const float pixel_error = std::max(2.0f, 2.0f * current_depth.cols / neural_width);
    if (!cv::solvePnPRansac(object_points, current_pixels, intrinsics, distortion, rvec, translation,
                           false, 120, pixel_error, 0.995, inliers, cv::SOLVEPNP_EPNP) ||
        inliers.size() < min_inliers || inliers.size() * 3 < object_points.size()) {
        return std::nullopt;
    }

    std::vector<cv::Point3f> inlier_points;
    std::vector<cv::Point2f> inlier_pixels;
    for (int index : inliers) {
        inlier_points.push_back(object_points[index]);
        inlier_pixels.push_back(current_pixels[index]);
    }
    const auto coverage = cv::boundingRect(inlier_pixels);
    if (coverage.width < current_depth.cols * 0.12 || coverage.height < current_depth.rows * 0.12) {
        return std::nullopt;
    }
    cv::solvePnPRefineLM(inlier_points, inlier_pixels, intrinsics, distortion, rvec, translation);
    cv::Matx33d rotation;
    cv::Rodrigues(rvec, rotation);
    if (!cv::checkRange(cv::Mat(rotation)) || !cv::checkRange(cv::Mat(translation))) return std::nullopt;

    int depth_checks = 0;
    int depth_agreements = 0;
    for (size_t i = 0; i < inlier_points.size(); ++i) {
        const auto& point = inlier_points[i];
        const double projected_z = (rotation * cv::Vec3d(point.x, point.y, point.z) + translation)[2];
        if (projected_z <= 0) return std::nullopt;
        const double observed_z = sample_depth(current_depth, inlier_pixels[i], depth_factor, max_depth);
        if (observed_z <= 0) continue;
        ++depth_checks;
        if (std::abs(projected_z - observed_z) <= std::max(0.08, observed_z * 0.05)) ++depth_agreements;
    }
    if (depth_checks >= 10 && depth_agreements * 5 < depth_checks * 3) return std::nullopt;

    cv::Matx44d transform = cv::Matx44d::eye();
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) transform(row, col) = rotation(row, col);
        transform(row, 3) = translation[row];
    }
    return RelativePose{transform, static_cast<int>(inliers.size())};
}

} // namespace pocket
