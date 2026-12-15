#pragma once

#include "vk_device.h"

#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <vector>

/// Chunked truncated signed distance field on a borrowed Vulkan device. The preview thread retains
/// keyframe images and records integration and drawing on the same queue.
struct Volume {
    /// Initializes volume resources on the supplied device, which must outlive the volume.
    bool init(VkCore* core);
    /// Builds mesh drawing pipelines compatible with the supplied render pass.
    void createPipelines(VkRenderPass pass);
    /// Releases the render-pass-dependent mesh pipelines.
    void destroyPipelines();
    /// Releases volume resources before the preview device is destroyed.
    void shutdown();

    /// Resets frames, chunks and pending operations. Both voxel size and maximum depth use metres.
    void configure(float voxelSize, float maxDepthMeters);
    /// Copies a keyframe with row-major camera-to-world pose, aligned float depth in metres and RGB
    /// byte triples. Intrinsics use the same pixel grid. The first accepted frame sets the required
    /// dimensions until configure().
    ///
    /// Force bypasses the pose-change threshold. Baked frames no longer have source images and
    /// cannot be updated in place.
    void upsert(int id, const float pose[16], const float* depth, const uint8_t* rgb,
                int width, int height, float fx, float fy, float cx, float cy, bool force = false);
    /// Queues subtraction of a retained keyframe and defers image reclamation until its operations
    /// drain.
    void erase(int id);
    /// Sets the display camera independently of the poses used to integrate keyframes.
    void setView(const float pose[16], float fx, float fy, float cx, float cy, int width, int height);
    /// Selects the preview mode used when recording mesh draws.
    void setMode(int mode);
    /// Schedules remeshing of drawn chunks when frontier visibility changes.
    void setFrontier(bool enabled);

    /// Packs selected operations into host staging after the previous frame fence signals. Set
    /// allowOld to include backlog work during idle redraws.
    void prepare(bool allowOld);
    /// Reports whether an undrawn chunk or a leading addition needs a prompt redraw.
    bool pendingFresh() const;
    /// Records the prepared integration and marching cubes work into the caller's command buffer.
    void record(VkCommandBuffer cmd);
    /// Records surface drawing inside the render pass using the preview's aspect-fit scale.
    void draw(VkCommandBuffer cmd, float fitX, float fitY);

    /// Current number of live chunk slots.
    int chunkCount() const;
    /// Counts live chunks that are undrawn or have at least one queued operation.
    int chunkPending() const;
    /// Counts live chunks awaiting their first draw.
    int chunkUndrawn() const;
    /// Upper bound on simultaneous chunk slots.
    int chunkCap() const;
    /// Reads up to cap welded vertices as XYZ, normal and normalized RGB triples. Returns the vertex
    /// count and sets voxel in metres. Optional coverage receives packed XYZ samples from the full
    /// measured mesh.
    int copySurface(std::vector<float>& interleaved, float& voxel, int cap = 3000000,
                    std::vector<float>* coverage = nullptr) const;
    /// Builds the same seed and optional coverage from a binary Pocket Scanner PLY without accessing
    /// the GPU.
    int readMeshSeed(const char* path, std::vector<float>& interleaved, float& voxel, int cap = 3000000,
                     std::vector<float>* coverage = nullptr) const;
    /// Writes the review mesh and voxel spacing to a binary PLY for later display or training.
    bool saveMesh(const char* path) const;
    /// Restores cached PLY geometry for review without reintegrating source keyframes.
    bool loadMesh(const char* path, float depthMeters);
    /// Discards pending operations and the prepared batch.
    void dropQueue();
    /// Waits for GPU completion and releases volume buffers and frames so training can reuse memory.
    void dropHeavy();
    /// Restores device storage after the heavy volume resources have been dropped.
    bool ensureBuffers();
    /// Current preview mode shared with the presentation pass.
    int mode() const { return viewMode; }

private:
    /// Retained image data, last integrated pose and linked chunk slots for one keyframe.
    struct Kf {
        int id = -1;
        bool live = false;
        float pose[16]{};
        float fx = 0, fy = 0, cx = 0, cy = 0;
        int width = 0, height = 0;
        std::vector<float> depth;
        std::vector<uint8_t> color;
        std::vector<int> slots;
        bool retired = false;
    };
    /// Spatial block with contributing frame IDs and deferred draw and release state.
    struct Chunk {
        int x = 0, y = 0, z = 0;
        bool live = false;
        std::vector<int> kfs;
        bool meshed = false;
        bool drawn = false;
        bool pendingFree = false;
        bool cleared = false;
    };
    /// Queued contribution with its pose at enqueue time. Modes 1, 2 and 3 add, subtract and remesh
    /// respectively.
    struct Op {
        int slot = -1;
        int kfId = -1;
        int mode = 1;
        float pose[16]{};
        // Add of a keyframe that has no earlier op on this chunk. Pose updates
        // enqueue the subtract first, so their add is not leading.
        bool leads = false;
    };
    /// Operation selected for this command buffer with staging index and clear and extraction flags.
    struct Flush {
        int slot = -1;
        int kfId = -1;
        int mode = 1;
        int packed = 0;
        float pose[16]{};
        bool clearBefore = false;
        bool march = false;
        bool leads = false;
    };

    int findKf(int id) const;
    int allocKf();
    int chunkSlot(int x, int y, int z, bool create);
    /// Updates chunk membership and queues changes at the previous and current poses.
    void relink(Kf& kf, const float* oldPose);
    void removeKfFromChunk(int slot, Kf& kf, const float* pose);
    void enqueue(int slot, int kfId, int mode, const float* pose);
    void freeChunk(int slot);
    /// Reclaims retired frames and chunk slots once pending operations stop referencing them.
    void reap();
    bool poseClose(const float* a, const float* b, float maxTrans, float maxRot) const;
    /// Coalesces queued edits for a frame in an undrawn chunk into one addition at the new pose.
    bool retargetUndrawn(int slot, int kfId, const float* pose);
    bool redundant(int slot, const float* pose, int selfId) const;
    /// Frees an old keyframe's image storage while retaining its pose for redundancy checks.
    bool bakeOldest();
    const float* poseOf(int id) const;
    void bindStorage(ComputeKernel& kernel, int binding, VkBuffer buffer, VkDeviceSize bytes) const;

    VkCore* core = nullptr;
    VkRenderPass pass = VK_NULL_HANDLE;
    ComputeKernel integrate{};
    ComputeKernel clearDraw{};
    ComputeKernel clampDraw{};
    ComputeKernel marching{};
    VkPipelineLayout meshLayout = VK_NULL_HANDLE;
    VkPipeline wirePipeline = VK_NULL_HANDLE;
    VkPipeline shadedPipeline = VK_NULL_HANDLE;
    Buffer voxels{};
    Buffer vertices{};
    Buffer lineIndices{};
    Buffer triDraw{};
    Buffer lineDraw{};
    Buffer depthImage{};
    Buffer colorImage{};
    Buffer stageDepth{};
    Buffer stageColor{};
    float voxelSize = 0.04f;
    float maxDepth = 6.f;
    int imageW = 0;
    int imageH = 0;
    int maxKeyframes = 64;
    std::vector<Kf> keyframes;
    std::vector<Chunk> chunks;
    std::unordered_map<int64_t, int> chunkIndex;
    /// Pose retained after the original keyframe buffers have been evicted.
    struct BakedPose {
        float pose[16]{};
    };
    std::unordered_map<int, BakedPose> baked;
    std::vector<Op> ops;
    Flush flushes[16]{};
    int flushCount = 0;
    std::vector<int> picked;
    bool showFrontier = false;
    int flushCursor = 0;
    bool loggedFull = false;
    bool loggedBake = false;
    std::atomic<int> liveChunks{0};
    float viewPose[16]{};
    float viewFx = 0, viewFy = 0, viewCx = 0, viewCy = 0;
    int viewW = 0, viewH = 0;
    bool viewValid = false;
    int viewMode = 0;
    bool ready = false;
};
