#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <random>
#include <set>
#include <stdexcept>

#include "refiner.h"

namespace rgbd {
namespace {

/// Back-projects keypoints whose 5×5 depth patch supports a stable depth estimate. Keeps the
/// corresponding descriptor rows in the same order.
Features lift(const std::vector<cv::Point2f>& pixels, const cv::Mat& desc, const cv::Mat& z16, double scale,
              Camera camera) {
    Features out;
    for (int k = 0; k < int(pixels.size()); ++k) {
        const auto uv = pixels[k];
        int x = cvRound(uv.x), y = cvRound(uv.y);
        if (x < 2 || y < 2 || x >= z16.cols - 2 || y >= z16.rows - 2) continue;
        std::array<uint16_t, 25> patch;
        for (int dy = -2; dy <= 2; ++dy)
            std::copy_n(z16.ptr<uint16_t>(y + dy) + x - 2, 5, patch.begin() + (dy + 2) * 5);
        std::sort(patch.begin(), patch.end());
        double z = patch[12] / scale;
        if (z <= .2 || z >= 6 || (patch[19] - patch[5]) / scale > .025 + .012 * z * z) continue;
        out.points.push_back(camera.lift(uv.x, uv.y, z));
        out.descriptors.push_back(desc.row(k));
    }
    return out;
}

/// Appends mutual descriptor matches that pass the nearest-neighbor ratio test.
void mutual(const Features& a, const Features& b, float ratio, std::vector<Match>& pairs) {
    if (a.points.size() < 2 || b.points.size() < 2) return;
    // Both descriptor families have unit L2 norm. One score matrix serves both directions.
    cv::Mat scores;
    cv::gemm(a.descriptors, b.descriptors, 1, cv::noArray(), 0, scores, cv::GEMM_2_T);
    std::vector<int> best(scores.cols, -1), forward(scores.rows, -1);
    std::vector<float> maximum(scores.cols, -2);
    for (int i = 0; i < scores.rows; ++i) {
        const float* row = scores.ptr<float>(i);
        float first = -2, second = -2;
        int idx = -1;
        for (int j = 0; j < scores.cols; ++j) {
            if (row[j] > maximum[j]) {
                maximum[j] = row[j];
                best[j] = i;
            }
            if (row[j] > first) {
                second = first;
                first = row[j];
                idx = j;
            } else if (row[j] > second)
                second = row[j];
        }
        if (1 - first < ratio * ratio * (1 - second)) forward[i] = idx;
    }
    for (int i = 0; i < scores.rows; ++i) {
        int j = forward[i];
        if (j >= 0 && best[j] == i) pairs.emplace_back(a.points[i], b.points[j]);
    }
}

using Indices = std::vector<int>;
/// Fits the rigid transform from first to second camera coordinates on the selected matches.
Pose fit(const std::vector<Match>& pairs, const Indices& ids) {
    Point a = Point::Zero(), b = Point::Zero();
    for (int k : ids) {
        a += pairs[k].first;
        b += pairs[k].second;
    }
    a /= ids.size();
    b /= ids.size();
    Eigen::Matrix3d cross = Eigen::Matrix3d::Zero();
    for (int k : ids) cross += (pairs[k].second - b) * (pairs[k].first - a).transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
    auto u = svd.matrixU();
    const auto vt = svd.matrixV().transpose();
    if ((u * vt).determinant() < 0) u.col(2) *= -1;
    Pose pose = Pose::Identity();
    pose.linear() = u * vt;
    pose.translation() = b - pose.linear() * a;
    return pose;
}

/// Rejects weak pair geometry with three-point RANSAC, consensus refitting and a world-space
/// consistency check against the initial poses.
std::vector<Match> verify(const std::vector<Match>& pairs, const Frame& a, const Frame& b, bool distant,
                          unsigned seed) {
    const size_t minimum = distant ? 12 : 7;
    if (pairs.size() < minimum) return {};
    std::mt19937 rng(seed);
    Indices best, sample(3);
    std::vector<double> limits;
    for (const auto& [x, y] : pairs) {
        double d = std::min(.09, .025 + .005 * (x.z() * x.z() + y.z() * y.z()));
        limits.push_back(d * d);
    }
    double cost = pairs.size();
    for (int trial = 0; trial < 98; ++trial) {
        if (trial < 96) {
            for (int& k : sample) k = int(rng() % pairs.size());
            const Point& x = pairs[sample[0]].first;
            if ((pairs[sample[1]].first - x).cross(pairs[sample[2]].first - x).norm() < .004) continue;
        } else {
            if (best.size() < minimum) return {};
            sample = best;
        }
        const Pose relative = fit(pairs, sample);
        double loss = 0;
        Indices ids;
        for (int k = 0; k < int(pairs.size()); ++k) {
            double e = (relative * pairs[k].first - pairs[k].second).squaredNorm() / limits[k];
            loss += std::min(e, 1.);
            if (e < 1) ids.push_back(k);
        }
        if (loss < cost || trial >= 96) {
            best.swap(ids);
            cost = loss;
        }
    }
    if (best.size() < minimum || best.size() * 4 < pairs.size()) return {};
    Point center = Point::Zero();
    std::vector<double> offsets;
    for (int k : best) {
        center += pairs[k].first;
        offsets.push_back((a.pose * pairs[k].first - b.pose * pairs[k].second).norm());
    }
    std::sort(offsets.begin(), offsets.end());
    if (offsets[offsets.size() / 2] > (distant ? .85 : .35)) return {};
    center /= best.size();
    Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
    for (int k : best) {
        const Point p = pairs[k].first - center;
        spread += p * p.transpose();
    }
    if (spread.jacobiSvd().singularValues()[1] < .04 * .04 * best.size()) return {};
    std::vector<Match> inliers;
    const int count = std::min<int>(64, best.size());
    for (int k = 0; k < count; ++k) inliers.push_back(pairs[best[k * (best.size() - 1) / (count - 1)]]);
    return inliers;
}

/// Builds temporal neighbors and optionally adds separated views with overlapping viewing
/// directions.
std::set<std::pair<int, int>> candidates(const std::vector<Frame>& frames, bool loops) {
    std::set<std::pair<int, int>> pairs;
    int n = int(frames.size());
    for (int i = 0; i < n; ++i) {
        const auto& a = frames[i].pose;
        std::vector<std::pair<double, int>> scores;
        for (int j = 0; j < n; ++j) {
            if (j == i || (!loops && std::abs(i - j) >= 20)) continue;
            if (std::abs(i - j) <= 5) {
                if (i < j) pairs.emplace(i, j);
                continue;
            }
            const auto& b = frames[j].pose;
            double cosine = a.linear().col(2).dot(b.linear().col(2));
            if (cosine < -.3) continue;
            double score = 2;
            for (double d : {1., 2., 3.5}) {
                Point p(0, 0, d);
                score = std::min(score, (a * p - b * p).norm() / d + .25 * (1 - cosine));
            }
            if (score <= 1.05) scores.emplace_back(score, j);
        }
        std::sort(scores.begin(), scores.end());
        Indices selected;
        for (const auto& entry : scores) {
            int j = entry.second;
            if (std::any_of(selected.begin(), selected.end(), [j](int k) { return std::abs(j - k) < 5; }))
                continue;
            selected.push_back(j);
            pairs.emplace(std::min(i, j), std::max(i, j));
            if (selected.size() == 12) break;
        }
    }
    return pairs;
}
}  // namespace

Frame prepare(const Pose& pose, Camera camera, const cv::Mat& luma, const cv::Mat& z16, double depthScale,
              const Extract& extract) {
    Frame frame;
    frame.pose = pose;
    frame.camera = camera;
    cv::Mat small, smooth, depth;
    cv::resize(luma, small, {384, 288}, 0, 0, cv::INTER_AREA);
    auto learned = extract(small);
    // Packed as all XY pairs followed by all 64-channel descriptors.
    if (learned.size() % 66 != 0) throw std::runtime_error("Invalid XFeat output");
    int n = int(learned.size() / 66);
    if (n) {
        std::vector<cv::Point2f> pixels;
        for (int k = 0; k < n; ++k)
            pixels.emplace_back((learned[2 * k] + .5f) * luma.cols / 384 - .5f,
                                (learned[2 * k + 1] + .5f) * luma.rows / 288 - .5f);
        frame.xfeat = lift(pixels, cv::Mat(n, 64, CV_32F, learned.data() + 2 * n), z16, depthScale, camera);
    }
    std::vector<cv::KeyPoint> keys;
    cv::Mat roots;
    cv::SIFT::create(650, 3, .015)->detectAndCompute(luma, cv::noArray(), keys, roots);
    std::vector<cv::Point2f> pixels;
    for (int i = 0; i < roots.rows; ++i) {
        pixels.push_back(keys[i].pt);
        cv::Mat row = roots.row(i);
        row /= cv::sum(row)[0] + 1e-8;
        cv::sqrt(row, row);
    }
    frame.sift = lift(pixels, roots, z16, depthScale, camera);

    cv::GaussianBlur(luma, smooth, {7, 7}, 1.6);
    cv::medianBlur(z16, depth, 5);
    // Keep only the half-resolution data needed by the dense iterations.
    frame.gray.create(luma.rows / 2, luma.cols / 2, CV_8U);
    frame.depth.create(frame.gray.size(), CV_16U);
    for (int y = 0; y < frame.gray.rows; ++y)
        for (int x = 0; x < frame.gray.cols; ++x) {
            frame.gray.at<uint8_t>(y, x) = smooth.at<uint8_t>(2 * y, 2 * x);
            frame.depth.at<uint16_t>(y, x) =
                cv::saturate_cast<uint16_t>(depth.at<uint16_t>(2 * y, 2 * x) * 1000. / depthScale);
        }
    return frame;
}

std::vector<Edge> matchFrames(std::vector<Frame>& frames, bool loops, const Progress& progress) {
    auto pairs = candidates(frames, loops);
    std::vector<Edge> edges;
    int done = 0;
    for (auto [i, j] : pairs) {
        if (done++ % 16 == 0) progress(0, done, int(pairs.size()));
        std::vector<Match> raw;
        mutual(frames[i].xfeat, frames[j].xfeat, .9f, raw);
        mutual(frames[i].sift, frames[j].sift, .83f, raw);
        auto matches = verify(raw, frames[i], frames[j], j - i >= 20, i * frames.size() + j);
        if (!matches.empty()) edges.push_back({i, j, std::move(matches)});
    }
    for (auto& f : frames) {
        f.xfeat = {};
        f.sift = {};
    }
    return edges;
}
}  // namespace rgbd
