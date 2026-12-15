/// @file
/// Single-use RGB-D refinement sessions owned by Kotlin RgbdRefiner instances.

#include <jni.h>

#include <stdexcept>

#include "refiner.h"

namespace {
using Frames = std::vector<rgbd::Frame>;
using Matrix = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;

/// Unwinds native work when a callback raises, leaving the Java exception pending.
void check(JNIEnv* env) {
    if (env->ExceptionCheck()) throw std::runtime_error("Java callback failed");
}

/// Preserves an existing Java exception or converts a native failure to IllegalStateException.
void fail(JNIEnv* env, const std::exception& e) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
}

std::vector<jbyte> bytes(JNIEnv* env, jbyteArray src, int size) {
    std::vector<jbyte> data(size);
    env->GetByteArrayRegion(src, 0, size, data.data());
    check(env);
    return data;
}
}  // namespace

/// Allocates the per-session frame vector. The caller must pass the handle to destroy.
extern "C" JNIEXPORT jlong JNICALL Java_com_pocketscanner_capture_RgbdRefiner_create(JNIEnv* env, jobject) {
    try {
        return reinterpret_cast<jlong>(new Frames());
    } catch (const std::exception& e) {
        fail(env, e);
        return 0;
    }
}

/// Deletes the frame vector. Zero is safe after the Kotlin wrapper clears its handle.
extern "C" JNIEXPORT void JNICALL Java_com_pocketscanner_capture_RgbdRefiner_destroy(JNIEnv*, jobject,
                                                                                     jlong handle) {
    delete reinterpret_cast<Frames*>(handle);
}

/// Copies strided YUYV and Z16 buffers for synchronous preparation. Only features, reduced images
/// and calibration survive this call.
extern "C" JNIEXPORT void JNICALL Java_com_pocketscanner_capture_RgbdRefiner_addFrame(
    JNIEnv* env, jobject self, jlong handle, jfloatArray pose, jint w, jint h, jfloat fx, jfloat fy,
    jfloat cx, jfloat cy, jfloat scale, jbyteArray color, jint colorStride, jbyteArray depth,
    jint depthStride) {
    try {
        Matrix m;
        env->GetFloatArrayRegion(pose, 0, 16, m.data());
        check(env);
        rgbd::Pose p;
        p.matrix() = m.cast<double>();
        auto yuyv = bytes(env, color, colorStride * h);
        auto z = bytes(env, depth, depthStride * h);
        cv::Mat luma;
        cv::extractChannel(cv::Mat(h, w, CV_8UC2, yuyv.data(), colorStride), luma, 0);
        luma.convertTo(luma, CV_8U, 255. / 219, -16 * 255. / 219);
        cv::Mat z16(h, w, CV_16U, z.data(), depthStride);
        auto extract = [&](const cv::Mat& gray) {
            auto method = env->GetMethodID(env->GetObjectClass(self), "features", "([B)[F");
            check(env);
            auto input = env->NewByteArray(gray.total());
            check(env);
            env->SetByteArrayRegion(input, 0, gray.total(), reinterpret_cast<const jbyte*>(gray.data));
            check(env);
            auto output = static_cast<jfloatArray>(env->CallObjectMethod(self, method, input));
            check(env);
            std::vector<float> data(env->GetArrayLength(output));
            if (!data.empty()) env->GetFloatArrayRegion(output, 0, data.size(), data.data());
            check(env);
            return data;
        };
        reinterpret_cast<Frames*>(handle)->push_back(
            rgbd::prepare(p, {fx, fy, cx, cy}, luma, z16, scale, extract));
    } catch (const std::exception& e) {
        fail(env, e);
    }
}

/// Consumes descriptors and returns consecutive row-major 4×4 poses. The five output statistics are
/// fit, distant and held-out pair counts followed by median errors in metres before and after
/// optimization.
extern "C" JNIEXPORT jfloatArray JNICALL Java_com_pocketscanner_capture_RgbdRefiner_finish(
    JNIEnv* env, jobject self, jlong handle, jboolean loops, jfloatArray stats) {
    try {
        auto method = env->GetMethodID(env->GetObjectClass(self), "progress", "(III)V");
        check(env);
        auto progress = [&](int stage, int done, int total) {
            env->CallVoidMethod(self, method, stage, done, total);
            check(env);
        };
        auto& frames = *reinterpret_cast<Frames*>(handle);
        auto edges = rgbd::matchFrames(frames, loops, progress);
        auto result = rgbd::solve(frames, edges, progress);
        float values[] = {float(result.pairs), float(result.distant), float(result.checked),
                          float(result.before), float(result.after)};
        env->SetFloatArrayRegion(stats, 0, 5, values);
        check(env);
        auto output = env->NewFloatArray(result.poses.size() * 16);
        check(env);
        int offset = 0;
        for (const auto& pose : result.poses) {
            Matrix m = pose.matrix().cast<float>();
            env->SetFloatArrayRegion(output, offset, 16, m.data());
            check(env);
            offset += 16;
        }
        return output;
    } catch (const std::exception& e) {
        fail(env, e);
        return nullptr;
    }
}
