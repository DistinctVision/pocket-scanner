package com.pocketscanner.capture

import android.content.Context
import android.graphics.SurfaceTexture
import android.util.Log
import android.view.Surface
import android.view.TextureView
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * One Vulkan device draws both the color preview and the colorized depth preview.
 * The handler thread owns the native handle. Surface changes replace the presentation
 * target while the volume and training state stay with the device.
 */
class VkPreview(context: Context) : TextureView(context), TextureView.SurfaceTextureListener {
    private val pending = AtomicReference<Pending?>(null)
    private val poseFrame = AtomicReference<PoseFrame?>(null)
    var onAttached: ((VkPreview) -> Unit)? = null

    init {
        isOpaque = true
        surfaceTextureListener = this
        if (anchor == null) anchor = this
    }

    /**
     * Replaces the pending camera image. The GPU thread reads [data] asynchronously using a byte
     * stride, so leave the array unchanged.
     */
    fun submitYuyv(data: ByteArray, width: Int, height: Int, stride: Int) {
        pending.set(Pending.Yuyv(data, width, height, stride))
        engine()?.post { drain() }
    }

    /**
     * Queues a colorized frame by reference. A newer preview submission may replace it before
     * upload.
     */
    fun submitRgb(data: ByteArray, width: Int, height: Int, stride: Int, format: Int) {
        pending.set(Pending.Rgb(data, width, height, stride, format))
        engine()?.post { drain() }
    }

    /** Posts a change to the shared renderer's display mode. */
    fun setMode(mode: Int) {
        engine()?.post {
            val handle = sharedHandle
            if (handle != 0L) nativeSetMode(handle, mode)
        }
    }

    /** Requests that the renderer update the displayed surface frontier. */
    fun setFrontier(enabled: Boolean) {
        engine()?.post {
            val handle = sharedHandle
            if (handle != 0L) nativeSetFrontier(handle, enabled)
        }
    }

    /**
     * Copies a row-major camera-to-world transform and queues intrinsics in pixels at the given
     * image size.
     */
    fun setView(pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        val copy = pose.copyOf(16)
        engine()?.post {
            val handle = sharedHandle
            if (handle != 0L) nativeSetView(handle, copy, fx, fy, cx, cy, width, height)
        }
    }

    /** Show this color frame and this pose in one present, so the mesh matches the picture. */
    fun submitPoseFrame(
        data: ByteArray,
        width: Int,
        height: Int,
        stride: Int,
        pose: FloatArray,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        imageWidth: Int,
        imageHeight: Int,
    ): Boolean {
        val loop = engine() ?: return false
        poseFrame.set(
            PoseFrame(
                data.copyOf(),
                width,
                height,
                stride,
                pose.copyOf(16),
                fx,
                fy,
                cx,
                cy,
                imageWidth,
                imageHeight,
            ),
        )
        loop.post { drainPose() }
        return true
    }

    /** Last published count of live volume chunks. */
    fun chunkCount(): Int = shownChunks.get()

    /** Last count of live chunks awaiting their first draw or further updates. */
    fun chunkPending(): Int = shownPending.get()

    /** Last published count of live chunks awaiting their first draw. */
    fun chunkUndrawn(): Int = shownUndrawn.get()

    /** Last reported capacity of the native chunk pool. */
    fun chunkCap(): Int = shownCap.get()

    /**
     * Posts a volume reset with voxel size and depth cutoff in metres. Returns false if the GPU
     * loop is absent.
     */
    fun meshConfigure(voxelSize: Float, maxDepth: Float): Boolean {
        val loop = engine() ?: return false
        loop.post {
            val handle = sharedHandle
            if (handle != 0L) {
                nativeMeshConfigure(handle, voxelSize, maxDepth)
                publishChunks(handle)
            }
        }
        return true
    }

    /**
     * Queues a keyframe with aligned metric depth and RGB bytes. Success indicates submission only.
     *
     * The pose is always copied. With [force], the arrays are retained by reference for a rebuild
     * and must remain immutable until the GPU thread consumes them.
     */
    fun meshUpsert(
        id: Int,
        pose: FloatArray,
        depth: FloatArray,
        color: ByteArray,
        width: Int,
        height: Int,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        force: Boolean = false,
    ): Boolean {
        val loop = engine() ?: return false
        val poseCopy = pose.copyOf(16)
        // Forced rebuilds use immutable Held snapshots. Avoid queuing another full scan on the heap.
        val depthCopy = if (force) depth else depth.copyOf()
        val colorCopy = if (force) color else color.copyOf()
        loop.post {
            if (poseFrame.get() != null) drainPose()
            val handle = sharedHandle
            if (handle != 0L) {
                nativeMeshUpsert(
                    handle, id, poseCopy, depthCopy, colorCopy, width, height, fx, fy, cx, cy, force,
                )
                publishChunks(handle)
            }
        }
        return true
    }

    /** Schedules removal of a keyframe's contribution by map ID. */
    fun meshErase(id: Int) {
        engine()?.post {
            val handle = sharedHandle
            if (handle != 0L) {
                nativeMeshErase(handle, id)
                publishChunks(handle)
            }
        }
    }

    /** Rebinds an available texture when returning from another preview activity. */
    fun reclaim() {
        val texture = surfaceTexture ?: return
        if (!isAvailable || width <= 0 || height <= 0) return
        bind(texture, width, height)
    }

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
        bind(surface, width, height)
    }

    /**
     * Transfers presentation to this view on the GPU thread, reusing the device and volume across
     * activities.
     */
    private fun bind(texture: SurfaceTexture, width: Int, height: Int) {
        val created = Surface(texture)
        val loop = engineLoop()
        loop.post {
            if (owner === this && bound != null) {
                created.release()
                return@post
            }
            val previous = bound
            owner = this
            if (sharedHandle == 0L) {
                sharedHandle = nativeCreate(created)
                if (sharedHandle == 0L) {
                    Log.e(TAG, "vulkan preview failed to start")
                    created.release()
                    owner = null
                    return@post
                }
            } else if (!nativeAdopt(sharedHandle, created)) {
                Log.e(TAG, "vulkan preview failed to rebind")
            }
            val handle = sharedHandle
            if (handle != 0L) nativeResize(handle, width, height)
            if (previous !== created) previous?.release()
            bound = created
            drain()
            if (!redrawing) {
                redrawing = true
                loop.post(redraw)
            }
            Handler(Looper.getMainLooper()).post { onAttached?.invoke(this) }
        }
    }

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
        engine()?.post {
            val handle = sharedHandle
            if (handle != 0L && owner === this) nativeResize(handle, width, height)
            if (owner === this) drain()
        }
    }

    /** Detaches only the current owner. The shared renderer stays alive for the next surface. */
    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        val done = CountDownLatch(1)
        val loop = engine()
        if (loop == null) {
            done.countDown()
        } else {
            loop.post {
                if (owner === this) {
                    val handle = sharedHandle
                    if (handle != 0L) nativeDetach(handle)
                    bound?.release()
                    bound = null
                    owner = null
                }
                done.countDown()
            }
        }
        done.await(2, TimeUnit.SECONDS)
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit

    private fun publishChunks(handle: Long) {
        shownChunks.set(nativeChunkCount(handle))
        shownPending.set(nativeChunkPending(handle))
        shownUndrawn.set(nativeChunkUndrawn(handle))
        shownCap.set(nativeChunkCap(handle))
    }

    private fun drain() {
        val frame = pending.getAndSet(null) ?: return
        val handle = sharedHandle
        if (handle == 0L) return
        when (frame) {
            is Pending.Yuyv -> nativeUploadYuyv(handle, frame.data, frame.width, frame.height, frame.stride)
            is Pending.Rgb -> nativeUploadRgb(handle, frame.data, frame.width, frame.height, frame.stride, frame.format)
        }
    }

    private fun drainPose() {
        val frame = poseFrame.getAndSet(null) ?: return
        val handle = sharedHandle
        if (handle == 0L) return
        nativeSetView(handle, frame.pose, frame.fx, frame.fy, frame.cx, frame.cy, frame.imageWidth, frame.imageHeight)
        nativeUploadYuyv(handle, frame.data, frame.width, frame.height, frame.stride)
    }

    /** Latest unpaired preview image waiting for upload. */
    private sealed class Pending {
        class Yuyv(val data: ByteArray, val width: Int, val height: Int, val stride: Int) : Pending()
        class Rgb(val data: ByteArray, val width: Int, val height: Int, val stride: Int, val format: Int) : Pending()
    }

    /** Owned color and pose copies from the same observation for a synchronized present. */
    private class PoseFrame(
        val data: ByteArray,
        val width: Int,
        val height: Int,
        val stride: Int,
        val pose: FloatArray,
        val fx: Float,
        val fy: Float,
        val cx: Float,
        val cy: Float,
        val imageWidth: Int,
        val imageHeight: Int,
    )

    private external fun nativeCreate(surface: Surface): Long
    private external fun nativeAdopt(handle: Long, surface: Surface): Boolean
    private external fun nativeDetach(handle: Long)
    private external fun nativeResize(handle: Long, width: Int, height: Int)
    private external fun nativeUploadYuyv(handle: Long, data: ByteArray, width: Int, height: Int, stride: Int)
    private external fun nativeUploadRgb(handle: Long, data: ByteArray, width: Int, height: Int, stride: Int, format: Int)
    private external fun nativeDestroy(handle: Long)
    private external fun nativeSetMode(handle: Long, mode: Int)
    private external fun nativeSetFrontier(handle: Long, enabled: Boolean)
    private external fun nativeSetView(
        handle: Long, pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int,
    )
    private external fun nativeMeshConfigure(handle: Long, voxelSize: Float, maxDepth: Float)
    private external fun nativeMeshUpsert(
        handle: Long, id: Int, pose: FloatArray, depth: FloatArray, color: ByteArray,
        width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float, force: Boolean,
    )
    private external fun nativeMeshErase(handle: Long, id: Int)
    private external fun nativeChunkCount(handle: Long): Int
    private external fun nativeChunkPending(handle: Long): Int
    private external fun nativeChunkUndrawn(handle: Long): Int
    private external fun nativeChunkCap(handle: Long): Int
    private external fun nativeRedraw(handle: Long): Boolean
    private external fun nativeCopySurface(handle: Long, voxelOut: FloatArray): FloatArray?
    private external fun nativeSaveMesh(handle: Long, path: String): Boolean
    private external fun nativeLoadMesh(handle: Long, path: String, depthMeters: Float): Boolean
    private external fun nativeDropQueue(handle: Long)
    private external fun nativeCaptureSeed(handle: Long, cap: Int, collectCoverage: Boolean): Boolean
    private external fun nativeCaptureSeedFromFile(handle: Long, path: String, cap: Int, collectCoverage: Boolean): Boolean
    private external fun nativeTakeSeedCoverage(handle: Long): FloatArray?
    private external fun nativeSplatError(handle: Long): String
    private external fun nativeSplatHyper(handle: Long): String
    private external fun nativeSeedVoxel(handle: Long): Float
    private external fun nativeSplatGaussianCount(handle: Long): Int
    private external fun nativeSplatConfigure(handle: Long, longTraining: Boolean, interval: Int, threshold: Float)
    private external fun nativeSplatSetResolution(handle: Long, width: Int, height: Int): Boolean
    private external fun nativeSplatInitFromSeed(handle: Long, views: Int, width: Int, height: Int, budget: Int, meanSteps: Int, gridSteps: Int): Boolean
    private external fun nativeDropMesh(handle: Long)
    private external fun nativeSplatInit(
        handle: Long, verts: FloatArray, voxel: Float, views: Int, width: Int, height: Int, budget: Int, meanSteps: Int, gridSteps: Int,
    ): Boolean
    private external fun nativeSplatStep(
        handle: Long, rgb: FloatArray, depth: FloatArray, pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float,
        view: Int, updateGauss: Boolean, updateGrid: Boolean, metricsAfter: Boolean, metrics: FloatArray,
    ): Boolean
    private external fun nativeSplatRender(
        handle: Long, pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float, corrected: Boolean,
    ): ByteArray?
    private external fun nativeSplatWritePly(handle: Long, path: String): Boolean

    /** Reads nine floats per measured vertex (XYZ, normal, RGB) and the voxel size in metres. */
    fun copySurface(): Pair<FloatArray, Float>? = onGpu(null) { view, handle ->
        if (handle == 0L) return@onGpu null
        val voxel = FloatArray(1)
        val data = view.nativeCopySurface(handle, voxel) ?: return@onGpu null
        data to voxel[0]
    }

    /** Writes the current review surface to a binary PLY on the GPU thread. */
    fun saveMesh(path: String): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeSaveMesh(handle, path)
    }

    /** Loads a cached review PLY instead of replaying the source frames. */
    fun loadMesh(path: String, depthMeters: Float): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeLoadMesh(handle, path, depthMeters)
    }

    /** Discards queued volume work while retaining the current surface. */
    fun dropQueue() {
        onGpu(Unit) { view, handle ->
            if (handle != 0L) view.nativeDropQueue(handle)
        }
    }

    /**
     * Retains up to [cap] measured vertices natively and optionally collects full-surface samples
     * for view selection.
     */
    fun captureSeed(cap: Int, collectCoverage: Boolean): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeCaptureSeed(handle, cap, collectCoverage)
    }

    /** Builds the native seed directly from a saved mesh without a GPU surface readback. */
    fun captureSeedFromFile(path: String, cap: Int, collectCoverage: Boolean): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeCaptureSeedFromFile(handle, path, cap, collectCoverage)
    }

    /** Transfers packed world XYZ samples out of the seed cache once. Returns null when unavailable. */
    fun takeSeedCoverage(): FloatArray? = onGpu(null) { view, handle ->
        if (handle == 0L) null else view.nativeTakeSeedCoverage(handle)
    }

    /** Returns the trainer's most recent diagnostic, or an empty string when unavailable. */
    fun splatError(): String = onGpu("") { view, handle ->
        if (handle == 0L) "" else view.nativeSplatError(handle)
    }

    /** Returns the native run configuration as JSON, falling back to an empty object. */
    fun splatHyperJson(): String = onGpu("{}") { view, handle ->
        if (handle == 0L) "{}" else view.nativeSplatHyper(handle)
    }

    /** Voxel spacing in metres for the captured mesh seed, or zero when unavailable. */
    fun seedVoxel(): Float = onGpu(0f) { view, handle ->
        if (handle == 0L) 0f else view.nativeSeedVoxel(handle)
    }

    /** Number of active Gaussians after the most recent population update. */
    fun splatGaussianCount(): Int = onGpu(0) { view, handle ->
        if (handle == 0L) 0 else view.nativeSplatGaussianCount(handle)
    }

    /** Selects the profile and densification parameters before initializing a run. */
    fun splatConfigure(longTraining: Boolean, interval: Int, threshold: Float) {
        onGpu(Unit) { view, handle ->
            if (handle != 0L) view.nativeSplatConfigure(handle, longTraining, interval, threshold)
        }
    }

    /** Changes raster dimensions while preserving scene parameters and optimizer history. */
    fun splatSetResolution(width: Int, height: Int): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeSplatSetResolution(handle, width, height)
    }

    /**
     * Initializes the trainer from the captured native seed. An attempted initialization consumes
     * the seed even if it fails.
     */
    fun splatInitFromSeed(views: Int, width: Int, height: Int, budget: Int, meanSteps: Int, gridSteps: Int): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeSplatInitFromSeed(handle, views, width, height, budget, meanSteps, gridSteps)
    }

    /** Releases heavy volume storage after capturing a seed, leaving the trainer and seed intact. */
    fun dropMesh() {
        onGpu(Unit) { view, handle ->
            if (handle != 0L) view.nativeDropMesh(handle)
        }
    }

    /** Initializes a run from packed XYZ, normal and RGB float triples per vertex. */
    fun splatInit(verts: FloatArray, voxel: Float, views: Int, width: Int, height: Int, budget: Int, meanSteps: Int, gridSteps: Int): Boolean =
        onGpu(false) { view, handle ->
            handle != 0L && view.nativeSplatInit(handle, verts, voxel, views, width, height, budget, meanSteps, gridSteps)
        }

    /**
     * Runs one view using normalized RGB, depth in metres and the compact grid index [view]. With
     * [metricsAfter], color metrics reflect any grid update.
     *
     * Returns L1, SSIM, PSNR, inverse-depth loss, matched and target pixel counts, absolute error
     * sum in metres and squared error sum in square metres, or null on failure. The last four
     * values are populated only when [metricsAfter] is true and [updateGauss] is false.
     */
    fun splatStep(
        rgb: FloatArray,
        depth: FloatArray,
        pose: FloatArray,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        view: Int,
        updateGauss: Boolean,
        updateGrid: Boolean,
        metricsAfter: Boolean,
    ): FloatArray? = onGpu(null) { gpu, handle ->
        if (handle == 0L) return@onGpu null
        val metrics = FloatArray(8)
        val ok = gpu.nativeSplatStep(
            handle, rgb, depth, pose, fx, fy, cx, cy, view, updateGauss, updateGrid, metricsAfter, metrics,
        )
        if (ok) metrics else null
    }

    /**
     * Returns packed RGB bytes. With [corrected], reads the last corrected image and ignores the
     * new camera. Otherwise renders at the supplied pose and intrinsics.
     */
    fun splatRender(pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float, corrected: Boolean): ByteArray? =
        onGpu(null) { view, handle ->
            if (handle == 0L) null else view.nativeSplatRender(handle, pose, fx, fy, cx, cy, corrected)
        }

    /** Exports active Gaussian parameters to a scene PLY. */
    fun splatWritePly(path: String): Boolean = onGpu(false) { view, handle ->
        handle != 0L && view.nativeSplatWritePly(handle, path)
    }

    companion object {
        const val TAG = "pocket-vk"
        private val shownChunks = AtomicInteger(0)
        private val shownPending = AtomicInteger(0)
        private val shownUndrawn = AtomicInteger(0)
        private val shownCap = AtomicInteger(0)
        private val gate = Any()
        @Volatile private var sharedHandle = 0L
        private var worker: HandlerThread? = null
        private var loop: Handler? = null
        private var owner: VkPreview? = null
        private var anchor: VkPreview? = null
        private var bound: Surface? = null
        private var redrawing = false

        private val redraw = object : Runnable {
            override fun run() {
                val view = owner ?: anchor
                val handle = sharedHandle
                if (owner != null) {
                    owner?.drainPose()
                    owner?.drain()
                }
                if (view != null && handle != 0L) {
                    view.nativeRedraw(handle)
                    view.publishChunks(handle)
                }
                // A zero delay kept this thread inside marching cubes and the pose frame never ran.
                // Finished mesh used to fall back to 200 ms, which showed the review camera at 5 Hz.
                loop?.postDelayed(this, 50L)
            }
        }

        /** Returns the shared engine anchor, which may differ from the current surface owner. */
        internal fun current(): VkPreview? = anchor

        private fun engine(): Handler? = loop

        /**
         * Runs [body] inline on the GPU thread or posts it and waits up to 180 seconds. The handle
         * can be zero. A timeout returns [fallback] without cancelling the posted work.
         */
        internal fun <T> onGpu(fallback: T, body: (VkPreview, Long) -> T): T {
            val handler = loop ?: return fallback
            val view = anchor ?: return fallback
            if (Looper.myLooper() == handler.looper) return body(view, sharedHandle)
            val box = AtomicReference(fallback)
            val done = CountDownLatch(1)
            handler.post {
                try {
                    val current = anchor ?: view
                    box.set(body(current, sharedHandle))
                } catch (error: Throwable) {
                    Log.e(TAG, "gpu", error)
                } finally {
                    done.countDown()
                }
            }
            done.await(180, TimeUnit.SECONDS)
            return box.get()
        }

        private fun engineLoop(): Handler {
            synchronized(gate) {
                val existing = loop
                if (existing != null) return existing
                val thread = HandlerThread("pocket-vk")
                thread.start()
                worker = thread
                val created = Handler(thread.looper)
                loop = created
                return created
            }
        }

        /**
         * Schedules teardown of the shared renderer and its handler thread at the end of the
         * capture session.
         */
        fun shutdown() {
            val handler = loop ?: return
            val done = CountDownLatch(1)
            handler.post {
                val view = anchor
                val handle = sharedHandle
                sharedHandle = 0L
                redrawing = false
                handler.removeCallbacks(redraw)
                if (view != null && handle != 0L) view.nativeDestroy(handle)
                bound?.release()
                bound = null
                owner = null
                shownChunks.set(0)
                shownPending.set(0)
                shownCap.set(0)
                done.countDown()
            }
            done.await(2, TimeUnit.SECONDS)
            worker?.quitSafely()
            synchronized(gate) {
                loop = null
                worker = null
            }
        }

        init {
            System.loadLibrary("pocket_vk")
        }
    }
}
