/// @file
/// Stella tracking and map access serialized by the Kotlin tracker lock.

#include <jni.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <android/log.h>
#include <opencv2/imgproc.hpp>

#include "refine.h"
#include "slam_tracker.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/publish/map_publisher.h"
#include "stella_vslam/system.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "pocket-slam", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "pocket-slam", __VA_ARGS__)

namespace {

using Tracker = pocket::SlamTracker;

jbyteArray copy_image(JNIEnv* env, const cv::Mat& gray) {
    auto image = env->NewByteArray(static_cast<jsize>(gray.total()));
    if (image != nullptr) {
        env->SetByteArrayRegion(image, 0, static_cast<jsize>(gray.total()),
                                reinterpret_cast<const jbyte*>(gray.data));
    }
    return image;
}

/// Calls the Kotlin matcher synchronously with resized grayscale images and the reference timestamp.
std::optional<std::vector<float>> match_features(
    JNIEnv* env, jobject matcher, const cv::Mat& reference, const cv::Mat& current,
    double reference_time) {
    auto type = env->GetObjectClass(matcher);
    if (type == nullptr) return std::nullopt;
    auto method = env->GetMethodID(type, "match", "([B[BD)[F");
    if (method == nullptr) return std::nullopt;
    auto reference_image = copy_image(env, reference);
    if (env->ExceptionCheck()) return std::nullopt;
    auto current_image = copy_image(env, current);
    if (env->ExceptionCheck()) return std::nullopt;
    auto result = static_cast<jfloatArray>(
        env->CallObjectMethod(matcher, method, reference_image, current_image, reference_time));
    if (env->ExceptionCheck() || result == nullptr) return std::nullopt;
    std::vector<float> pairs(env->GetArrayLength(result));
    if (!pairs.empty()) env->GetFloatArrayRegion(result, 0, static_cast<jsize>(pairs.size()), pairs.data());
    if (env->ExceptionCheck()) return std::nullopt;
    return pairs;
}

void write_pose(JNIEnv* env, jfloatArray output, const std::array<float, 17>& pose) {
    if (output != nullptr && env->GetArrayLength(output) >= static_cast<jsize>(pose.size())) {
        env->SetFloatArrayRegion(output, 0, static_cast<jsize>(pose.size()), pose.data());
    }
}

void throw_runtime(JNIEnv* env, const char* message) {
    env->ThrowNew(env->FindClass("java/lang/RuntimeException"), message);
}

} // namespace

/// Starts a tracker owned by the Kotlin wrapper until nativeStop.
extern "C" JNIEXPORT jlong JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeStart(JNIEnv* env, jobject, jstring vocab, jstring config) {
    const char* vocab_chars = env->GetStringUTFChars(vocab, nullptr);
    const char* config_chars = env->GetStringUTFChars(config, nullptr);
    const std::string vocab_path = vocab_chars == nullptr ? "" : vocab_chars;
    const std::string config_path = config_chars == nullptr ? "" : config_chars;
    if (vocab_chars != nullptr) {
        env->ReleaseStringUTFChars(vocab, vocab_chars);
    }
    if (config_chars != nullptr) {
        env->ReleaseStringUTFChars(config, config_chars);
    }
    try {
        auto tracker = std::make_unique<Tracker>(vocab_path, config_path);
        LOGI("stella started");
        return reinterpret_cast<jlong>(tracker.release());
    } catch (const std::exception& error) {
        LOGE("start: %s", error.what());
        throw_runtime(env, error.what());
        return 0;
    }
}

/// Borrows aligned YUYV and Z16 arrays during tracking. Writes a validity flag and a row-major
/// camera-to-world matrix into the 17-float output.
extern "C" JNIEXPORT jstring JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeFeed(
    JNIEnv* env, jobject, jlong handle, jbyteArray color, jint width, jint height, jint stride,
    jbyteArray depth, jint depth_w, jint depth_h, jint depth_stride, jdouble timestamp,
    jfloatArray pose_out, jobject matcher) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) {
        throw_runtime(env, "tracker is not running");
        return nullptr;
    }
    write_pose(env, pose_out, {});
    if (width != depth_w || height != depth_h || width <= 0 || height <= 0) {
        return env->NewStringUTF("color and depth sizes differ");
    }
    jbyte* color_ptr = env->GetByteArrayElements(color, nullptr);
    jbyte* depth_ptr = env->GetByteArrayElements(depth, nullptr);
    if (color_ptr == nullptr || depth_ptr == nullptr) {
        if (color_ptr != nullptr) {
            env->ReleaseByteArrayElements(color, color_ptr, JNI_ABORT);
        }
        if (depth_ptr != nullptr) {
            env->ReleaseByteArrayElements(depth, depth_ptr, JNI_ABORT);
        }
        throw_runtime(env, "missing frame buffer");
        return nullptr;
    }
    std::string line;
    try {
        cv::Mat yuyv(height, width, CV_8UC2, color_ptr, static_cast<size_t>(stride));
        cv::Mat gray;
        cv::cvtColor(yuyv, gray, cv::COLOR_YUV2GRAY_YUY2);
        cv::Mat depth_mat(depth_h, depth_w, CV_16UC1, depth_ptr, static_cast<size_t>(depth_stride));
        pocket::FeatureMatcher match;
        if (matcher != nullptr) {
            match = [env, matcher](const cv::Mat& reference, const cv::Mat& current, double reference_time) {
                auto pairs = match_features(env, matcher, reference, current, reference_time);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    LOGE("neural recovery JNI failed");
                }
                return pairs;
            };
        }
        const auto result = tracker->feed(gray, depth_mat, timestamp, match);
        write_pose(env, pose_out, result.pose);
        line = result.state;
        if (!result.recovery_error.empty()) LOGE("neural recovery: %s", result.recovery_error.c_str());
        if (result.matches >= 0) {
            LOGI("neural recovery: %d matches, %d inliers, %.0f ms",
                 result.matches, result.inliers, result.inference_ms);
        }
        if (result.just_lost) LOGI("tracking lost at %.3f s", timestamp);
        if (result.recovered_ms) {
            LOGI("tracking recovered via %s after %.0f ms", result.submitted_prior ? "neural prior" : "ORB",
                 *result.recovered_ms);
        }
        if (result.submitted_prior) LOGI("neural recovery: Stella %s", line.c_str());
    } catch (const std::exception& error) {
        LOGE("feed: %s", error.what());
        line = error.what();
    }
    env->ReleaseByteArrayElements(color, color_ptr, JNI_ABORT);
    env->ReleaseByteArrayElements(depth, depth_ptr, JNI_ABORT);
    return env->NewStringUTF(line.c_str());
}

/// Copies a bounded suffix of the published map. Negative IDs mark unusable entries. A return value
/// equal to capacity may mean earlier keyframes were truncated.
extern "C" JNIEXPORT jint JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeCopyKeyframes(
    JNIEnv* env, jobject, jlong handle, jintArray ids, jdoubleArray times, jfloatArray poses) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr || ids == nullptr || times == nullptr || poses == nullptr) {
        return 0;
    }
    const jsize cap = std::min(env->GetArrayLength(ids), env->GetArrayLength(times));
    if (cap <= 0 || env->GetArrayLength(poses) < cap * 16) return 0;
    std::vector<std::shared_ptr<stella_vslam::data::keyframe>> keyframes;
    tracker->system()->get_map_publisher()->get_keyframes(keyframes);
    const int total = static_cast<int>(keyframes.size());
    const int count = std::min(total, static_cast<int>(cap));
    const int begin = total - count;
    if (begin > 0) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            LOGE("keyframe list truncated at %d of %d", cap, total);
        }
    }
    std::vector<jint> idOut(count);
    std::vector<jdouble> timeOut(count);
    std::vector<jfloat> poseOut(static_cast<size_t>(count) * 16);
    for (int i = 0; i < count; ++i) {
        const auto& keyframe = keyframes[static_cast<size_t>(begin + i)];
        if (!keyframe || keyframe->will_be_erased()) {
            idOut[i] = -1;
            continue;
        }
        idOut[i] = static_cast<jint>(keyframe->id_);
        timeOut[i] = keyframe->timestamp_;
        const stella_vslam::Mat44_t pose = keyframe->get_pose_wc();
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                poseOut[static_cast<size_t>(i) * 16 + row * 4 + col] = static_cast<float>(pose(row, col));
            }
        }
    }
    env->SetIntArrayRegion(ids, 0, count, idOut.data());
    env->SetDoubleArrayRegion(times, 0, count, timeOut.data());
    env->SetFloatArrayRegion(poses, 0, count * 16, poseOut.data());
    return count;
}

namespace {

/// JNI callback context valid only on the originating thread during a synchronous refinement pass.
struct RefineTick {
    JNIEnv* env;
    jobject listener;
    jmethodID method;
};

void refine_tick(int done, int total, void* user) {
    auto* tick = static_cast<RefineTick*>(user);
    if (tick == nullptr || tick->listener == nullptr || tick->method == nullptr) return;
    tick->env->CallVoidMethod(tick->listener, tick->method, done, total);
    if (tick->env->ExceptionCheck()) tick->env->ExceptionClear();
}

RefineTick make_tick(JNIEnv* env, jobject listener) {
    RefineTick tick{env, listener, nullptr};
    if (listener == nullptr) return tick;
    jclass type = env->GetObjectClass(listener);
    tick.method = env->GetMethodID(type, "onCount", "(II)V");
    if (env->ExceptionCheck()) env->ExceptionClear();
    return tick;
}

} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeFreeze(JNIEnv* env, jobject, jlong handle) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) return;
    try {
        pocket_freeze(tracker->system());
    } catch (const std::exception& error) {
        LOGE("freeze: %s", error.what());
        throw_runtime(env, error.what());
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeLocalBa(JNIEnv* env, jobject, jlong handle, jobject listener) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) return 0;
    try {
        RefineTick tick = make_tick(env, listener);
        return pocket_local_ba(tracker->system(), refine_tick, &tick);
    } catch (const std::exception& error) {
        LOGE("local BA: %s", error.what());
        throw_runtime(env, error.what());
        return 0;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeSearchLoops(JNIEnv* env, jobject, jlong handle, jobject listener) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) return 0;
    try {
        RefineTick tick = make_tick(env, listener);
        return pocket_search_loops(tracker->system(), refine_tick, &tick);
    } catch (const std::exception& error) {
        LOGE("loops: %s", error.what());
        throw_runtime(env, error.what());
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeResume(JNIEnv* env, jobject, jlong handle) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) return;
    try {
        pocket_resume(tracker->system());
    } catch (const std::exception& error) {
        LOGE("resume: %s", error.what());
        throw_runtime(env, error.what());
    }
}

/// Shuts down Stella and deletes the tracker. The caller must serialize this with all other handle
/// access.
extern "C" JNIEXPORT void JNICALL
Java_com_pocketscanner_capture_StellaTracker_nativeStop(JNIEnv*, jobject, jlong handle) {
    auto* tracker = reinterpret_cast<Tracker*>(handle);
    if (tracker == nullptr) {
        return;
    }
    try {
        tracker->system()->shutdown();
    } catch (const std::exception& error) {
        LOGE("stop: %s", error.what());
    }
    delete tracker;
}
