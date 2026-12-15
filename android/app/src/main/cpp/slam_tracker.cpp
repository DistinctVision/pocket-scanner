#include "slam_tracker.h"

#include <exception>
#include <utility>

#include <Eigen/LU>
#include <opencv2/imgproc.hpp>

#include "neural_pose.h"
#include "stella_vslam/camera/perspective.h"
#include "stella_vslam/config.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/publish/frame_publisher.h"
#include "stella_vslam/publish/map_publisher.h"
#include "stella_vslam/system.h"

namespace pocket {
namespace {

using Clock = std::chrono::steady_clock;

/// Resizes luma for the matcher while depth and calibration remain on the full camera grid.
cv::Mat model_image(const cv::Mat& gray) {
    cv::Mat resized;
    cv::resize(gray, resized, {neural_width, neural_height}, 0, 0, cv::INTER_AREA);
    return resized;
}

} // namespace

SlamTracker::SlamTracker(const std::string& vocab_path, const std::string& config_path) {
    // Stella can parallelize ORB pyramid levels with its own workers.
    cv::setNumThreads(1);
    auto config = std::make_shared<stella_vslam::config>(config_path);
    slam_ = std::make_shared<stella_vslam::system>(config, vocab_path);
    slam_->startup();
}

void SlamTracker::remember(const cv::Mat& gray, const cv::Mat& depth,
                           const stella_vslam::Mat44_t& pose, double timestamp) {
    if (!latest_.gray.empty() &&
        (earlier_.empty() || latest_.timestamp - earlier_.front().timestamp >= 0.5)) {
        earlier_.push_front(std::move(latest_));
        if (earlier_.size() > 3) earlier_.pop_back();
    }
    // Frames can point into caller-owned buffers that are reused on the next feed.
    gray.copyTo(latest_.gray);
    depth.copyTo(latest_.depth);
    latest_.pose_wc = pose;
    latest_.timestamp = timestamp;
    recovery_attempts_ = 0;
}

bool SlamTracker::request_recovery(const cv::Mat& gray, const cv::Mat& depth,
                                  const FeatureMatcher& match, TrackingResult& result) {
    const auto now = Clock::now();
    // A prior takes precedence over Stella's global BoW recovery for one frame.
    if (!match || !neural_available_ || !lost_since_ || latest_.gray.empty() ||
        tried_prior_last_frame_ || now < next_recovery_) return false;
    const auto* camera = dynamic_cast<const stella_vslam::camera::perspective*>(slam_->get_camera());
    if (camera == nullptr || !camera->is_valid_shape(gray)) return false;

    // Keep the retry interval and the newest reference available through a blackout.
    cv::Scalar contrast;
    cv::meanStdDev(gray, cv::noArray(), contrast);
    if (contrast[0] < 2.0) return false;

    next_recovery_ = now + std::chrono::milliseconds(400);
    const size_t slot = recovery_attempts_++ % (1 + earlier_.size());
    const auto& reference = slot == 0 ? latest_ : earlier_[slot - 1];
    auto matches = match(model_image(reference.gray), model_image(gray), reference.timestamp);
    if (!matches) {
        neural_available_ = false;
        return false;
    }

    const auto relative = estimate_neural_pose(
        *matches, reference.depth, depth, camera->cv_cam_matrix_, camera->cv_dist_params_,
        slam_->depthmap_factor_, camera->depth_thr_);
    result.matches = static_cast<int>(matches->size() / 4);
    result.inliers = relative ? relative->inliers : 0;
    result.inference_ms = std::chrono::duration<double, std::milli>(Clock::now() - now).count();
    if (!relative) return false;

    stella_vslam::Mat44_t reference_wc = reference.pose_wc;
    std::vector<std::shared_ptr<stella_vslam::data::keyframe>> keyframes;
    slam_->get_map_publisher()->get_keyframes(keyframes);
    for (const auto& keyframe : keyframes) {
        if (keyframe && keyframe->timestamp_ == reference.timestamp && !keyframe->will_be_erased()) {
            reference_wc = keyframe->get_pose_wc();
            break;
        }
    }
    stella_vslam::Mat44_t current_from_reference;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) current_from_reference(row, col) = relative->current_from_reference(row, col);
    }
    const stella_vslam::Mat44_t current_wc = reference_wc * current_from_reference.inverse();
    return slam_->relocalize_by_pose(current_wc);
}

TrackingResult SlamTracker::feed(const cv::Mat& gray, const cv::Mat& depth,
                                 double timestamp, const FeatureMatcher& match) {
    TrackingResult result;
    try {
        result.submitted_prior = request_recovery(gray, depth, match, result);
    } catch (const std::exception& error) {
        result.recovery_error = error.what();
    }
    tried_prior_last_frame_ = result.submitted_prior;
    const auto pose = slam_->feed_RGBD_frame(gray, depth, timestamp);
    if (pose) {
        result.pose[0] = 1.f;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) result.pose[1 + row * 4 + col] = static_cast<float>((*pose)(row, col));
        }
    }

    const std::string state = slam_->get_frame_publisher()->get_tracking_state();
    if (state == "Lost") {
        result.state = "lost";
        result.just_lost = !lost_since_;
        if (result.just_lost) lost_since_ = timestamp;
        return result;
    }
    if (state == "Tracking") {
        result.state = "tracking";
        if (lost_since_ && pose) result.recovered_ms = (timestamp - *lost_since_) * 1000;
        if (match && neural_available_ && pose) remember(gray, depth, *pose, timestamp);
    } else if (state == "Initializing") {
        result.state = "initializing";
        latest_ = RecoveryFrame{};
        earlier_.clear();
        recovery_attempts_ = 0;
    }
    lost_since_.reset();
    return result;
}

} // namespace pocket
