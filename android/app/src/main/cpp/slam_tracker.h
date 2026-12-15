/// @file
/// Live tracking and optional pose recovery for Android and desktop replay.

#pragma once

#include <array>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "stella_vslam/type.h"

namespace stella_vslam {
class system;
}

namespace pocket {

/// Synchronous callback on two grayscale model images. The timestamp identifies the reference in
/// seconds. Return packed reference and current XY pairs in model pixels, an empty vector for no
/// matches, or std::nullopt to disable neural recovery.
using FeatureMatcher = std::function<std::optional<std::vector<float>>(
    const cv::Mat& reference, const cv::Mat& current, double reference_time)>;

/// Tracking status and optional recovery diagnostics for one frame. A negative matches count means
/// no match result was recorded. Recovery duration uses frame timestamps, while inference timing
/// uses a monotonic clock.
struct TrackingResult {
    const char* state = "no-pose";
    std::array<float, 17> pose{}; // Valid flag followed by the row-major camera-to-world matrix.
    bool just_lost = false;
    std::optional<double> recovered_ms;
    bool submitted_prior = false;
    int matches = -1;
    int inliers = 0;
    double inference_ms = 0;
    std::string recovery_error;
};

/// Shared Android and desktop tracking session. Serialize access to this instance and shut down the
/// underlying Stella system before releasing it.
class SlamTracker {
public:
    /// Starts Stella with the supplied vocabulary and RGB-D camera configuration.
    SlamTracker(const std::string& vocab_path, const std::string& config_path);
    /// Tracks one aligned 8-bit grayscale and 16-bit depth pair at a timestamp in seconds. Input
    /// storage is borrowed for this call. Supply an empty matcher to use Stella recovery alone.
    TrackingResult feed(const cv::Mat& gray, const cv::Mat& depth,
                        double timestamp, const FeatureMatcher& match);
    /// Returns the borrowed Stella system for map inspection, refinement and shutdown.
    stella_vslam::system* system() const { return slam_.get(); }

private:
    /// Owned frame copies and camera-to-world pose retained for later relocalization attempts.
    struct RecoveryFrame {
        cv::Mat gray;
        cv::Mat depth;
        stella_vslam::Mat44_t pose_wc;
        double timestamp = 0;
    };

    /// Updates the most recent good frame and a small history of time-separated references.
    void remember(const cv::Mat& gray, const cv::Mat& depth,
                  const stella_vslam::Mat44_t& pose, double timestamp);
    /// Attempts a rate-limited pose prior after tracking loss. A true result indicates submission.
    /// The next tracking state determines whether recovery succeeded.
    bool request_recovery(const cv::Mat& gray, const cv::Mat& depth,
                          const FeatureMatcher& match, TrackingResult& result);

    std::shared_ptr<stella_vslam::system> slam_;
    RecoveryFrame latest_;
    std::deque<RecoveryFrame> earlier_;
    std::chrono::steady_clock::time_point next_recovery_{};
    size_t recovery_attempts_ = 0;
    std::optional<double> lost_since_;
    bool neural_available_ = true;
    bool tried_prior_last_frame_ = false;
};

} // namespace pocket
