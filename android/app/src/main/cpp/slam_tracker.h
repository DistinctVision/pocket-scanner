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

// Images are resized to XFeat input dimensions. Pairs are x0, y0, x1, y1.
// A missing result indicates an inference failure. An empty vector is a valid result.
using FeatureMatcher = std::function<std::optional<std::vector<float>>(
    const cv::Mat& reference, const cv::Mat& current, double reference_time)>;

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

class SlamTracker {
public:
    SlamTracker(const std::string& vocab_path, const std::string& config_path);
    TrackingResult feed(const cv::Mat& gray, const cv::Mat& depth,
                        double timestamp, const FeatureMatcher& match);
    stella_vslam::system* system() const { return slam_.get(); }

private:
    struct RecoveryFrame {
        cv::Mat gray;
        cv::Mat depth;
        stella_vslam::Mat44_t pose_wc;
        double timestamp = 0;
    };

    void remember(const cv::Mat& gray, const cv::Mat& depth,
                  const stella_vslam::Mat44_t& pose, double timestamp);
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
