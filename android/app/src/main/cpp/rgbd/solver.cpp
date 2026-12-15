#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "refiner.h"

namespace rgbd {
namespace {
using Mat3 = Eigen::Matrix3d;
using Twist = Eigen::Matrix<double, 6, 1>;
using Jacobian = Eigen::Matrix<double, 3, 6>;
using Block = Eigen::Matrix<double, 6, 6>;
using Poses = std::vector<Pose>;

/// Derivative of a transformed point for a left pose increment, with translation before rotation.
Jacobian action(const Point& p) {
    Jacobian j;
    j << 1, 0, 0, 0, p.z(), -p.y(), 0, 1, 0, -p.z(), 0, p.x(), 0, 0, 1, p.y(), -p.x(), 0;
    return j;
}

/// Propagate two pixels of keypoint uncertainty and range-dependent axial noise.
Mat3 covariance(const Pose& pose, const Point& x, double focal) {
    Mat3 jac = pose.linear();
    jac.leftCols<2>() *= 2 * x.z() / focal;
    jac.col(2) = pose.linear() * x * (.005 / x.z() + .005 * x.z());
    return jac * jac.transpose();
}

/// Accumulates a 6×6 normal block and gradient for all residuals on a single camera pair.
struct Terms {
    Block h = Block::Zero();
    Twist g = Twist::Zero();
    void point(const Point& p, const Point& q, const Mat3& weight) {
        const Jacobian j = action((p + q) * .5);
        const Jacobian wj = weight * j;
        h.noalias() += j.transpose() * wj;
        g.noalias() += wj.transpose() * (p - q);
    }
    void scalar(const Twist& j, double weight, double error) {
        h.noalias() += (weight * j) * j.transpose();
        g += weight * error * j;
    }
};

/// Sparse normal system with camera zero fixed. Opposite Jacobians at a shared linearization
/// point let the solver accumulate a single block per pair.
class System {
    std::vector<Block> diagonal;
    std::vector<Eigen::Triplet<double>> blocks;
    Eigen::VectorXd rhs;

    void insert(int i, int j, const Block& h) {
        if (!i || !j) return;
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) blocks.emplace_back(6 * (i - 1) + r, 6 * (j - 1) + c, h(r, c));
    }

   public:
    explicit System(int n) : diagonal(n, Block::Zero()), rhs(Eigen::VectorXd::Zero(6 * (n - 1))) {}
    /// Adds a pair with i less than j. The sparse solve reads only the lower triangle.
    void add(int i, int j, const Terms& t) {
        diagonal[i] += t.h;
        diagonal[j] += t.h;
        insert(j, i, -t.h);  // SimplicialLDLT consumes the lower triangle.
        if (i) rhs.segment<6>(6 * (i - 1)) -= t.g;
        rhs.segment<6>(6 * (j - 1)) += t.g;
    }
    /// Solves the damped system and applies left increments to every pose except the anchor.
    void update(Poses& poses) {
        for (int i = 1; i < int(poses.size()); ++i) {
            Block h = diagonal[i];
            h.diagonal().array() += 1. + 1e-5 * diagonal[i].diagonal().array();
            insert(i, i, h);
        }
        Eigen::SparseMatrix<double> h(rhs.size(), rhs.size());
        h.setFromTriplets(blocks.begin(), blocks.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(h);
        if (solver.info() != Eigen::Success) throw std::runtime_error("Singular RGB-D system");
        Eigen::VectorXd dx = solver.solve(rhs);
        if (!dx.allFinite()) throw std::runtime_error("Non-finite RGB-D update");
        for (int i = 1; i < int(poses.size()); ++i) {
            Twist step = dx.segment<6>(6 * (i - 1));
            const Point w = step.tail<3>();
            if (w.norm() > 1e-12) poses[i].prerotate(Eigen::AngleAxisd(w.norm(), w.normalized()));
            poses[i].pretranslate(step.head<3>());
        }
    }
};

double intensity(const cv::Mat& gray, double u, double v) {
    int x = int(u), y = int(v);
    double a = u - x, b = v - y;
    const auto* top = gray.ptr<uint8_t>(y) + x;
    const auto* bottom = gray.ptr<uint8_t>(y + 1) + x;
    return (1 - b) * ((1 - a) * top[0] + a * top[1]) + b * ((1 - a) * bottom[0] + a * bottom[1]);
}

/// Projects samples from one half-resolution view into the other and adds robust point-to-plane and
/// brightness residuals for consistent depths.
void dense(Terms& t, const Frame& from, const Frame& to, const Pose& a, const Pose& b, int iteration,
           std::mt19937& rng) {
    const auto& k = from.camera;
    const auto& l = to.camera;
    const Camera src{k.fx / 2, k.fy / 2, k.cx / 2, k.cy / 2}, dst{l.fx / 2, l.fy / 2, l.cx / 2, l.cy / 2};
    const Pose inverse = b.inverse();
    const auto& g = to.gray;
    for (int sample = 0; sample < 240; ++sample) {
        const int x = 4 + rng() % (from.gray.cols - 8), y = 4 + rng() % (from.gray.rows - 8);
        double z = from.depth.at<uint16_t>(y, x) * .001;
        if (z <= .2 || z >= 6) continue;
        const Point p = a * src.lift(x, y, z), q = inverse * p;
        if (q.z() <= .2) continue;
        const double u = dst.fx * q.x() / q.z() + dst.cx, v = dst.fy * q.y() / q.z() + dst.cy;
        if (u <= 4 || v <= 4 || u >= g.cols - 5 || v >= g.rows - 5) continue;
        int col = cvRound(u), row = cvRound(v);
        auto depth = [&](int dx, int dy) { return .001 * to.depth.at<uint16_t>(row + dy, col + dx); };
        double target = depth(0, 0), dz = q.z() - target;
        if (target <= .2 || target >= 6 || std::abs(dz) > (iteration < 3 ? .12 : .075)) continue;
        const Jacobian jac = inverse.linear() * action(p);
        double right = depth(3, 0), left = depth(-3, 0), down = depth(0, 3), up = depth(0, -3);
        auto range = std::minmax({right, left, down, up});
        if (range.first > .2 && range.second - range.first < .06 * target) {
            Point horizontal = dst.lift(col + 3, row, right) - dst.lift(col - 3, row, left);
            Point vertical = dst.lift(col, row + 3, down) - dst.lift(col, row - 3, up);
            Point n = horizontal.cross(vertical).normalized();
            double e = n.dot(q) * dz / q.z(), sigma = .009 + .003 * target * target;
            t.scalar(jac.transpose() * n, 2 / (sigma * sigma + e * e), e);
        }
        // Bilinearly sampled Sobel derivatives without storing two float images per view.
        double gx = 0, gy = 0;
        for (int s = -1; s <= 1; ++s) {
            double factor = s == 0 ? .25 : .125;
            gx += factor * (intensity(g, u + 1, v + s) - intensity(g, u - 1, v + s));
            gy += factor * (intensity(g, u + s, v + 1) - intensity(g, u + s, v - 1));
        }
        gx *= dst.fx;
        gy *= dst.fy;
        Point grad(gx, gy, -(gx * q.x() + gy * q.y()) / q.z());
        double e = intensity(g, u, v) - from.gray.at<uint8_t>(y, x);
        t.scalar(jac.transpose() * grad / q.z(), 4 / (100 + e * e), e);
    }
}

/// Returns the median Euclidean separation in metres across matched points on the selected edges.
double medianError(const Poses& poses, const std::vector<const Edge*>& edges) {
    std::vector<double> errors;
    for (const Edge* edge : edges)
        for (const auto& [x, y] : edge->matches)
            errors.push_back((poses[edge->i] * x - poses[edge->j] * y).norm());
    if (errors.empty()) return 0;
    auto mid = errors.begin() + errors.size() / 2;
    std::nth_element(errors.begin(), mid, errors.end());
    return *mid;
}
}  // namespace

Result solve(const std::vector<Frame>& frames, const std::vector<Edge>& edges, const Progress& progress) {
    Result out;
    auto& poses = out.poses;
    for (const Frame& f : frames) poses.push_back(f.pose);
    std::vector<const Edge*> train, test;
    for (const auto& e : edges) {
        bool held = edges.size() >= 10 && (17 * e.i + 31 * e.j) % 10 == 0;
        (held ? test : train).push_back(&e);
        if (!held && e.j - e.i >= 20) ++out.distant;
    }
    if (train.empty() || poses.size() < 3) throw std::runtime_error("Not enough RGB-D matches");
    out.pairs = int(train.size());
    out.checked = int(test.size());
    const auto& check = test.empty() ? train : test;
    out.before = medianError(poses, check);
    const double scales[] = {.3, .2, .12, .08, .05};
    for (int step = 0; step < 19; ++step) {
        progress(1, step, 19);
        System system(int(poses.size()));
        std::mt19937 rng(step);
        for (const Edge* edge : train) {
            const int i = edge->i, j = edge->j;
            Terms t;
            for (const auto& [x, y] : edge->matches) {
                Point p = poses[i] * x, q = poses[j] * y, d = p - q;
                Mat3 weight;
                if (step < 5) {
                    const double scale = scales[step];
                    weight = Mat3::Identity() / (.025 * .025 * (1 + d.squaredNorm() / (scale * scale)));
                } else {
                    // Two-view RGB-D bundle adjustment with the common landmark eliminated.
                    weight = (covariance(poses[i], x, frames[i].camera.fx) +
                              covariance(poses[j], y, frames[j].camera.fx))
                                 .inverse();
                    weight /= 1 + d.dot(weight * d) / 12;
                }
                t.point(p, q, weight);
            }
            if (step >= 8) {
                int a = step % 2 ? j : i, b = step % 2 ? i : j;
                dense(t, frames[a], frames[b], poses[a], poses[b], step - 8, rng);
            }
            system.add(i, j, t);
        }
        // Weak relative-motion priors carry low-texture frames with their neighbors.
        for (int i = 0; i + 1 < int(poses.size()); ++i) {
            Terms t;
            Pose a = poses[i] * frames[i].pose.inverse(), b = poses[i + 1] * frames[i + 1].pose.inverse();
            for (int axis = 0; axis < 4; ++axis) {
                Point p = frames[i].pose.translation();
                if (axis < 3) p[axis] += 1;
                t.point(a * p, b * p, Mat3::Identity() / (.025 * .025));
            }
            system.add(i, i + 1, t);
        }
        system.update(poses);
    }
    out.after = medianError(poses, check);
    if (!std::isfinite(out.after) || out.after > out.before + 1e-5)
        throw std::runtime_error("RGB-D alignment regressed. Kept original poses");
    return out;
}
}  // namespace rgbd
