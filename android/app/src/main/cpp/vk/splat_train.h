#pragma once

#include "vk_device.h"

#include <cstdint>
#include <string>
#include <vector>

/// Optimizer, density and initialization settings plus the resolved budget, step horizons and scene
/// extent for a training run.
struct SplatHyper {
    float lrMean = 1.6e-4f;
    float lrMeanEnd = 0.01f;
    float lrScale = 5e-3f;
    float lrQuat = 1e-3f;
    float lrOpacity = 5e-2f;
    float lrColor = 2.5e-3f;
    float lrColorEnd = 1.f;
    float lrGrid = 2e-3f;
    float lrGridStart = 0.01f;
    float lrGridEnd = 0.01f;
    int gridWarmMax = 1000;
    int gridWarmDivisor = 5;

    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float adamEps = 1e-15f;

    float ssimWeight = 0.2f;
    float tvLambda = 0.01f;
    float depthLambda = 1e-2f;
    float depthMin = 0.05f;

    int densifyFrom = 500;
    int densifyUntil = 15000;
    int densifyInterval = 100;
    float gradThreshold = 2e-4f;
    float percentDense = 0.01f;
    float pruneScale = 0.1f;
    float minOpacity = 0.005f;
    float splitFactor = 1.6f;
    int opacityResetEvery = 3000;
    float opacityReset = 0.01f;
    int minKeep = 64;

    float seedOpacity = 0.5f;
    float seedContour = 0.75f;
    float seedThin = 0.1f;
    float extentFloor = 1.f;

    int budget = 0;
    int meanSteps = 1;
    int gridSteps = 1;
    float extent = 1.f;

    /// Serializes the effective settings for the run's hyperparameter record.
    std::string json() const;
};

/// One Gaussian training run on the preview queue. Call all methods on the Vulkan thread. The
/// borrowed VkCore must remain alive through destruction.
struct SplatTrainer {
    static constexpr int kMetricCount = 8;
    /// Associates the trainer with the preview device. Call configure() before init().
    explicit SplatTrainer(VkCore* core);
    /// Releases the training resources on the borrowed device.
    ~SplatTrainer();

    /// Selects the profile and density controls used for subsequent initialization.
    void configure(bool longProfile, int interval, float threshold);
    /// Initializes from count rows of nine floats each, ordered as XYZ in metres, unit normal and
    /// normalized RGB. Voxel size is in metres. The initial dimensions bound all later renders.
    bool init(const float* verts, int count, float voxel, int views, int width, int height, int budget, int meanSteps, int gridSteps);
    /// Changes active image and tile dimensions without resetting the optimizer. Each side must be
    /// at least 16 pixels and fit the initial allocation.
    bool setResolution(int width, int height);
    /// Processes one view using packed normalized RGB, optional metric depth and a row-major
    /// camera-to-world pose. Intrinsics must match the active resolution. The view index selects a
    /// persistent bilateral grid.
    ///
    /// Training reads color metrics before updates. Validation disables updateGauss and sets
    /// metricsAfter to measure after the optional grid update.
    ///
    /// The first four metrics are L1, SSIM, PSNR in dB and mean absolute inverse-depth error. For
    /// validation with depth, the next four are matched pixels, valid target pixels, absolute error
    /// sum in metres and squared error sum in square metres.
    bool step(const float* rgb, const float* depth, const float pose[16], float fx, float fy, float cx, float cy,
              int view, bool updateGauss, bool updateGrid, bool metricsAfter, float metrics[kMetricCount]);
    /// Renders a new camera without per-view correction into width × height packed RGB byte triples.
    bool render(const float pose[16], float fx, float fy, float cx, float cy, uint8_t* rgb);
    /// Copies the last corrected image to packed RGB bytes without projecting a new camera.
    bool readCorrected(uint8_t* rgb);
    /// Exports active Gaussians in binary PLY format, including log scales and rotation.
    bool writePly(const char* path);
    /// Releases run buffers and kernel resources while leaving the shared device alive.
    void destroy();

    /// Current population size after the last density update.
    int gaussianCount() const { return count; }
    /// Borrowed JSON text for the initialized run. Copy before reinitializing or destroying the
    /// trainer.
    const char* hyperJson() const { return hyperRecord.c_str(); }
    /// Active raster width in pixels.
    int viewWidth() const { return width; }
    /// Active raster height in pixels.
    int viewHeight() const { return height; }

private:
    struct Kernels;
    bool buffers();
    bool kernels();
    /// Orients the thin Gaussian axis along each seed normal and derives scale from voxel spacing.
    bool uploadGaussians(const float* verts, float voxel);
    bool uploadIdentity();
    /// Projects splats, orders their tile intersections by depth and composites the active image.
    bool projectAndBlend(const float pose[16], float fx, float fy, float cx, float cy, int mode);
    /// Reduces valid inverse-depth errors and computes the gradient weight. The quality pass also
    /// measures metric depth errors.
    bool depthLoss(const float* depth, bool measureQuality, float* metrics, float& weight);
    void recordSsimForward(VkCommandBuffer cmd);
    bool metricsOf(float* out);
    bool grow(void* buffer, uint64_t bytes);
    void bindScans();
    bool scratchFor(int n);
    /// Records one level of an exclusive prefix scan with offsets into the input and output buffers.
    bool recordScan(void* cmd, int level, int n, int inBase, int outBase);
    bool ensurePairs(int total);
    /// Stably sorts tile and depth keys while permuting the associated Gaussian indices.
    bool radixSort(int total);
    bool readBytes(const Buffer& src, void* dst, size_t bytes);
    bool writeBytes(const Buffer& dst, const void* src, size_t bytes);
    bool allocPopulation(int n, Buffer& gauss, Buffer& grad, Buffer& moment, Buffer& vel, Buffer& splat2d,
                         Buffer& tileCount, Buffer& tileOffset, Buffer& accum, Buffer& densify);
    void bindPopulation();
    /// Prunes, clones and splits the population while keeping the matching Adam state for surviving
    /// rows.
    bool densify();
    void fail(const char* text);

    VkCore* core = nullptr;
    Kernels* gpu = nullptr;
    int count = 0;
    int views = 0;
    int width = 0;
    int height = 0;
    int fullWidth = 0;
    int fullHeight = 0;
    int tilesX = 0;
    int tilesY = 0;
    int gaussStep = 0;
    int gridStep = 0;
    std::vector<int> gridViewSteps;
    int budget = 0;
    int capacity = 0;
    int meanSteps = 1;
    int gridSteps = 1;
    float extent = 1.f;
    bool longTraining = false;
    SplatHyper hyper;
    std::string hyperRecord;
    char error[160] = {};

public:
    /// Borrowed diagnostic text. Copy before another operation can replace it.
    const char* lastError() const { return error; }
};
