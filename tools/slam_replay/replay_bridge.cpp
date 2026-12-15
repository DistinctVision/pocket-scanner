/// @file
/// C ABI for the Python replay driver. Callbacks run synchronously on the feeding thread.

#include "slam_tracker.h"
#include "stella_vslam/system.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>

namespace {

/// Synchronous CPU callback. Input buffers hold width × height grayscale bytes. Write at most
/// max_pairs groups of four pixel coordinates and return the pair count, or a negative value on
/// failure.
using Matcher = int (*)(const uint8_t* reference, const uint8_t* current, int width, int height,
                        double reference_time, float* pairs, int max_pairs);
constexpr int max_pairs = 256;

/// ABI shared with the Python ctypes Frame. Keep field order and widths synchronized. The pose
/// starts with a validity flag and a negative recovered_ms means no recovery event.
struct ReplayFrame {
    const char* state;
    float pose[17];
    int matches;
    int inliers;
    int submitted_prior;
    double inference_ms;
    double recovered_ms;
};

} // namespace

/// Starts a tracker owned by the caller. Returns null and writes a diagnostic into the supplied
/// buffer on failure.
extern "C" pocket::SlamTracker* pocket_replay_start(
    const char* vocabulary, const char* config, char* error, size_t error_size) {
    try {
        return new pocket::SlamTracker(vocabulary, config);
    } catch (const std::exception& failure) {
        std::snprintf(error, error_size, "%s", failure.what());
        return nullptr;
    }
}

/// Borrows tightly packed 8-bit grayscale and 16-bit depth images for one frame at timestamp
/// seconds. Returns zero on success, including tracking loss, or -1 on a bridge error.
extern "C" int pocket_replay_feed(
    pocket::SlamTracker* tracker, uint8_t* gray, uint16_t* depth, int width, int height,
    double timestamp, Matcher matcher, ReplayFrame* frame, char* error, size_t error_size) {
    if (tracker == nullptr || gray == nullptr || depth == nullptr || frame == nullptr ||
        width <= 0 || height <= 0) {
        std::snprintf(error, error_size, "Invalid RGB-D frame");
        return -1;
    }
    try {
        pocket::FeatureMatcher match;
        if (matcher != nullptr) {
            match = [matcher](const cv::Mat& reference, const cv::Mat& current,
                              double time) -> std::optional<std::vector<float>> {
                std::vector<float> pairs(max_pairs * 4);
                const int count = matcher(reference.ptr<uint8_t>(), current.ptr<uint8_t>(),
                                          current.cols, current.rows, time, pairs.data(), max_pairs);
                if (count < 0 || count > max_pairs) return std::nullopt;
                pairs.resize(static_cast<size_t>(count) * 4);
                return pairs;
            };
        }
        const auto result = tracker->feed(cv::Mat(height, width, CV_8UC1, gray),
                                          cv::Mat(height, width, CV_16UC1, depth), timestamp, match);
        if (!result.recovery_error.empty()) {
            std::fprintf(stderr, "Neural recovery: %s\n", result.recovery_error.c_str());
        }
        frame->state = result.state;
        std::copy(result.pose.begin(), result.pose.end(), frame->pose);
        frame->matches = result.matches;
        frame->inliers = result.inliers;
        frame->submitted_prior = result.submitted_prior;
        frame->inference_ms = result.inference_ms;
        frame->recovered_ms = result.recovered_ms.value_or(-1);
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(error, error_size, "%s", failure.what());
        return -1;
    }
}

/// Stops Stella and deletes the tracker. Passing a null handle is safe.
extern "C" void pocket_replay_stop(pocket::SlamTracker* tracker) {
    if (tracker == nullptr) return;
    try {
        tracker->system()->shutdown();
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "Stella shutdown: %s\n", failure.what());
    }
    delete tracker;
}
