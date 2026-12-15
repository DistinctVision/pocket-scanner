#include <iostream>
#include <stdexcept>

#include "refiner.h"

namespace {
using namespace rgbd;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

/// Verifies recovery of known drift on a textured plane with RootSIFT alone, both with and without
/// loop candidates.
void testAlignment(bool loops) {
    cv::Mat gray(120, 160, CV_8U), z16(gray.size(), CV_16U, cv::Scalar(2000));
    cv::RNG(135).fill(gray, cv::RNG::UNIFORM, 0, 256);
    Frame first = prepare(Pose::Identity(), {145, 145, 80, 60}, gray, z16, 1000,
                          [](const cv::Mat&) { return std::vector<float>{}; });
    require(!first.sift.points.empty(), "RootSIFT fallback");
    std::vector<Frame> frames(27, first);
    for (int i = 0; i < int(frames.size()); ++i) frames[i].pose.translation().x() = .005 * i;
    auto progress = [](int, int, int) {};
    auto edges = matchFrames(frames, loops, progress);
    auto result = solve(frames, edges, progress);
    require(result.checked > 0 && result.after < .1 * result.before, "held-out error");
    require(result.poses.front().matrix().isIdentity(), "fixed reference");
    require(result.poses.back().translation().norm() < .01, "drift correction");
    require((result.distant > 0) == loops, "loop switch");
}

/// Checks that zero depth produces no lifted points and an empty graph cannot yield a solution.
void testMissingDepth() {
    cv::Mat gray(120, 160, CV_8U), depth = cv::Mat::zeros(gray.size(), CV_16U);
    cv::RNG(135).fill(gray, cv::RNG::UNIFORM, 0, 256);
    Frame f = prepare(Pose::Identity(), {145, 145, 80, 60}, gray, depth, 1000,
                      [](const cv::Mat&) { return std::vector<float>{}; });
    require(f.sift.points.empty(), "invalid depth accepted");
    try {
        solve({f, f, f}, {}, [](int, int, int) {});
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("empty graph accepted");
}
}  // namespace

int main() {
    testAlignment(true);
    testAlignment(false);
    testMissingDepth();
    std::cout << "RGB-D tests passed\n";
}
