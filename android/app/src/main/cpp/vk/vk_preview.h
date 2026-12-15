#pragma once

#include "vk_device.h"
#include "volume.h"
#include "splat_train.h"

#include <android/native_window.h>

#include <cstdint>
#include <vector>

/// Owns the shared Vulkan device, optional presentation window, volume and trainer. All entry points
/// run on the preview thread. Detaching a surface preserves compute resources until destroy().
struct Preview {
    /// Takes ownership of the acquired native window reference and initializes the device and
    /// presentation resources.
    bool create(ANativeWindow* window);
    /// Replaces the presentation target with an acquired window reference, reusing the device if
    /// available.
    bool adopt(ANativeWindow* window);
    /// Drops window-dependent resources while preserving scan and training state.
    void detach();
    /// Updates the presentation size in pixels.
    void resize(int width, int height);
    /// Stages an even-width YUYV frame and presents it after compute conversion. The byte stride
    /// must be divisible by four.
    void uploadYuyv(const uint8_t* data, int bytes, int width, int height, int stride);
    /// Expands RGB, BGR, RGBA or BGRA bytes into RGBA staging storage and presents the image.
    void uploadRgb(const uint8_t* data, int bytes, int width, int height, int stride, int format);
    /// Selects the color, depth or mesh display mode.
    void setMode(int mode);
    /// Updates the volume's frontier visualization.
    void setFrontier(bool enabled);
    /// Sets a row-major camera-to-world matrix and intrinsics at the supplied image resolution.
    void setView(const float pose[16], float fx, float fy, float cx, float cy, int width, int height);
    /// Clears volume contents and sets voxel spacing and depth cutoff in metres.
    void meshConfigure(float voxelSize, float maxDepthMeters);
    /// Forwards a keyframe to Volume::upsert() using packed RGB bytes and aligned depth in metres.
    void meshUpsert(int id, const float pose[16], const float* depth, const uint8_t* rgb,
                    int width, int height, float fx, float fy, float cx, float cy, bool force = false);
    /// Schedules removal of the identified keyframe from the volume.
    void meshErase(int id);
    /// Presents without uploading a camera frame. Returns whether fresh mesh work was pending before
    /// this draw, for scheduling the next redraw.
    bool redraw();
    /// Number of live chunks in the volume.
    int chunkCount() const;
    /// Live chunks awaiting their first draw or further queued updates.
    int chunkPending() const;
    /// Live chunks that have yet to be drawn.
    int chunkUndrawn() const;
    /// Maximum number of volume chunks.
    int chunkCap() const;
    /// Reads the measured surface into XYZ, normal and RGB float triples and returns the vertex
    /// count.
    int copySurface(std::vector<float>& interleaved, float& voxel);
    /// Waits for the in-flight frame and exports the review surface as a binary PLY.
    bool saveMesh(const char* path);
    /// Restores a saved review mesh with the requested depth cutoff in metres.
    bool loadMesh(const char* path, float depthMeters);
    /// Discards queued volume operations without releasing the mesh allocation.
    void dropQueue();
    /// Releases volume storage while preserving the separately captured native seed.
    void dropMesh();
    /// Replaces the native seed with at most cap measured vertices. Optional coverage samples
    /// describe the full surface before the budget cut.
    bool captureSeed(int cap, bool collectCoverage);
    /// Builds the same seed from a saved PLY without reading back the GPU volume.
    bool captureSeedFromFile(const char* path, int cap, bool collectCoverage);
    /// Transfers ownership of the packed world XYZ samples and empties the coverage cache.
    std::vector<float> takeSeedCoverage();
    /// Returns borrowed trainer diagnostics or an empty string when no trainer exists.
    const char* splatError() const;
    /// Returns borrowed configuration JSON or an empty object before a trainer exists.
    const char* splatHyper() const;
    /// Spacing in metres associated with the captured seed.
    float seedVoxel() const { return seedVoxelSize; }
    /// Active Gaussian count, or zero without a trainer.
    int splatGaussianCount() const;
    /// Creates the trainer if necessary and configures the next run.
    void splatConfigure(bool longTraining, int interval, float threshold);
    /// Selects a raster size within the initialized trainer's capacity.
    bool splatSetResolution(int width, int height);
    /// Initializes from the captured vertices and releases them after the attempt, including on
    /// failure.
    bool splatInitFromSeed(int views, int width, int height, int budget, int meanSteps, int gridSteps);
    /// Initializes directly from caller-provided seed rows in SplatTrainer::init() layout.
    bool splatInit(const float* verts, int count, float voxel, int views, int width, int height, int budget, int meanSteps, int gridSteps);
    /// Runs SplatTrainer::step() with the same view index, update flags and metric layout.
    bool splatStep(const float* rgb, const float* depth, const float pose[16], float fx, float fy, float cx, float cy,
                   int view, bool updateGauss, bool updateGrid, bool metricsAfter, float metrics[SplatTrainer::kMetricCount]);
    /// Renders a new view to packed RGB bytes at the active training resolution.
    bool splatRender(const float pose[16], float fx, float fy, float cx, float cy, uint8_t* rgb);
    /// Copies the previous step's corrected image without issuing a new render.
    bool splatRead(uint8_t* rgb);
    /// Exports the current Gaussian scene to a binary PLY.
    bool splatWritePly(const char* path);
    /// Active trainer width in pixels, or zero before trainer creation.
    int splatWidth() const;
    /// Active trainer height in pixels, or zero before trainer creation.
    int splatHeight() const;
    /// Releases the trainer, volume, presentation resources and Vulkan device.
    void destroy();

private:
    bool recreateSwapchain();
    void destroySwapchain();
    void releaseWindow();
    bool createGraphics();
    void destroyGraphics();
    bool ensureImages(int width, int height);
    bool ensureStaging(VkDeviceSize bytes);
    void writeDescriptors();
    void transition(VkCommandBuffer cmd, GpuImage& image, VkImageLayout next,
                    VkPipelineStageFlags dstStage, VkAccessFlags dstAccess);
    /// Records optional upload and integration work and draws the current preview to the swapchain.
    bool present(bool upload, bool fromYuyv, bool integrate);
    void destroyDepth();
    /// Waits for a pending frame fence before reusing its command buffer and staging memory.
    void waitInFlight();

    VkCore core;
    ANativeWindow* window = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;
    std::vector<VkFramebuffer> framebuffers;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkImage depthImage = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    Volume volume;
    SplatTrainer* splat = nullptr;
    std::vector<float> seed;
    float seedVoxelSize = 0.f;
    std::vector<float> seedCoverage;
    VkDescriptorSetLayout graphicsSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout graphicsLayout = VK_NULL_HANDLE;
    VkPipeline graphicsPipeline = VK_NULL_HANDLE;
    VkDescriptorPool graphicsPool = VK_NULL_HANDLE;
    VkDescriptorSet graphicsSet = VK_NULL_HANDLE;
    VkSampler linear = VK_NULL_HANDLE;
    VkSampler nearest = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkSemaphore renderFinished = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool fencePending = false;
    ComputeKernel yuyvKernel;
    GpuImage yuyvImage;
    GpuImage rgbaImage;
    Buffer staging;
    int viewWidth = 0;
    int viewHeight = 0;
    int frameWidth = 0;
    int idleStep = 0;
    int frameHeight = 0;
    uint32_t rowTexels = 0;
    bool descriptorsDirty = true;
    bool loggedFormat = false;
};
