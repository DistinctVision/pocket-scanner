package com.pocketscanner.capture

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.hardware.usb.UsbManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import com.intel.realsense.librealsense.Align
import com.intel.realsense.librealsense.CameraInfo
import com.intel.realsense.librealsense.Colorizer
import com.intel.realsense.librealsense.Config
import com.intel.realsense.librealsense.DepthSensor
import com.intel.realsense.librealsense.DeviceListener
import com.intel.realsense.librealsense.DistortionType
import com.intel.realsense.librealsense.Extension
import com.intel.realsense.librealsense.FrameSet
import com.intel.realsense.librealsense.Pipeline
import com.intel.realsense.librealsense.RsContext
import com.intel.realsense.librealsense.StreamFormat
import com.intel.realsense.librealsense.StreamType
import com.intel.realsense.librealsense.Sensor
import com.intel.realsense.librealsense.UsbUtilities
import com.intel.realsense.librealsense.VideoFrame
import com.intel.realsense.librealsense.VideoStreamProfile
import java.io.File
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/** Short device and connection summary for the capture screen. */
private data class UsbStatus(val headline: String, val detail: String)

/** Snapshot published to the UI across capture, refinement and review transitions. */
data class CaptureUi(
    val headline: String = "Plug in the Realsense-sensor",
    val deviceLine: String = "",
    val streamLine: String = "",
    val fps: Float = 0f,
    val track: TrackSample? = null,
    val detachCount: Int = 0,
    val saveLine: String = "",
    val phase: String = "idle",
    val refineDetail: String = "",
    val refineProgress: Float = 0f,
    val canCancelRgbd: Boolean = false,
    val framesOnDisk: Boolean = false,
    val saving: Boolean = false,
    val colorBitmap: Bitmap? = null,
    val profiles: List<String> = emptyList(),
    val selectedProfile: String = "",
)

/** Candidate combination of color and depth stream profiles for one pipeline start. */
private data class StreamRequest(
    val label: String,
    val depthIndex: Int,
    val depthW: Int,
    val depthH: Int,
    val depthFps: Int,
    val colorIndex: Int,
    val colorW: Int,
    val colorH: Int,
    val colorFps: Int,
    val colorFormat: StreamFormat,
    val depthEnabled: Boolean = true,
    val colorEnabled: Boolean = true,
)

/** One device-advertised stream profile used to build compatible requests. */
private data class VideoMode(
    val type: StreamType,
    val format: StreamFormat,
    val index: Int,
    val w: Int,
    val h: Int,
    val fps: Int,
)

/** Exported views, voxel size in metres and optional packed world XYZ samples for frame selection. */
data class SplatPrepared(
    val voxel: Float,
    val frames: List<TrainFrame>,
    val coverage: FloatArray?,
)

/**
 * Owns the RealSense pipeline on the camera thread and coordinates [StellaTracker], [MeshSync] and
 * [VkPreview]. Camera capture, pose estimation and Vulkan work run on separate workers.
 *
 * A live scan can pause mapping for review. Training takes over the GPU after exporting its inputs
 * and stops capture until [resumeAfterSplat].
 */
class RealSenseSession(
    private val context: Context,
    private val onUi: (CaptureUi) -> Unit,
) {
    private val main = Handler(Looper.getMainLooper())
    private val alive = AtomicBoolean(true)
    private val streaming = AtomicBoolean(false)
    private val snapshot = AtomicBoolean(false)
    private val detaches = AtomicInteger(0)
    private val wantedLabel = AtomicReference<String?>(null)

    @Volatile
    private var catalog: List<StreamRequest> = emptyList()

    @Volatile
    private var preview: VkPreview? = null
    private val previewKind = AtomicInteger(0)
    private val colorLockedToPose = AtomicBoolean(false)
    private val previewColors = ArrayDeque<PreviewColor>()
    private val previewColorLock = Any()
    private var loggedPreviewMiss = false
    private val settings = AtomicReference(ScanSettings())

    init {
        loadSettings()
    }
    private val recordFrames = AtomicBoolean(false)
    private val frontierOn = AtomicBoolean(false)
    private val volumeConfigured = AtomicBoolean(false)
    private val scanning = AtomicBoolean(false)
    private val scanDir = File(context.getExternalFilesDir(null), "scan-frames")
    private val cancelRgbd = AtomicBoolean(false)
    private val meshCacheGate = Any()
    private val meshFrozen = AtomicBoolean(false)
    /**
     * Document associated with the current review. Only documents saved here may receive a mesh
     * update.
     */
    private class ReviewTarget(val uri: Uri, val savedHere: Boolean)
    private val reviewTarget = AtomicReference<ReviewTarget?>(null)

    @Volatile
    private var mesh: MeshSync? = null

    @Volatile
    private var trackerRef: StellaTracker? = null
    private var loggedLuma = false
    private var nextColorPreviewNs = 0L
    private var nextDepthPreviewNs = 0L
    private var worker: Thread? = null

    @Volatile
    private var ui = CaptureUi()

    /** Restores display options and requests initial volume configuration for the attached view. */
    fun attachPreview(view: VkPreview?) {
        preview = view
        if (view == null) return
        view.setMode(previewKind.get())
        view.setFrontier(frontierOn.get())
        if (!volumeConfigured.get()) {
            val scan = settings.get()
            if (view.meshConfigure(scan.voxelCm / 100f, scan.depthMeters)) volumeConfigured.set(true)
        }
    }

    /** Detaches only if [view] is still current, so an old activity cannot unbind its replacement. */
    fun detachPreview(view: VkPreview) {
        if (preview === view) preview = null
    }

    /** Returns the current capture, review and training settings. */
    fun scanSettings(): ScanSettings = settings.get()

    /** Whether to display the frontier of the measured surface. */
    fun frontierEnabled(): Boolean = frontierOn.get()

    /** Whether diagnostic frame dumps are enabled. */
    fun recordingEnabled(): Boolean = recordFrames.get()

    /** Copies the lowest-ID stored keyframe pose, falling back to the live tracker. */
    fun firstKeyframePose(): FloatArray? {
        mesh?.oldestPose()?.let { return it }
        val frames = trackerRef?.copyKeyframes()?.frames ?: return null
        return frames.filter { it.id >= 0 }.minByOrNull { it.id }?.pose?.copyOf()
    }

    /** Prefers live camera calibration and falls back to the lens restored from a package. */
    fun viewLens(): ViewLens? {
        val track = ui.track
        if (track != null && track.fx > 0f && track.width > 0) {
            return ViewLens(track.fx, track.fy, track.cx, track.cy, track.width, track.height)
        }
        return mesh?.storedLens()
    }

    /**
     * Writes a new document asynchronously and reports completion through [CaptureUi]. An empty
     * export triggers an attempt to delete the destination.
     */
    fun savePackage(uri: Uri) {
        publish { it.copy(saving = true, saveLine = "") }
        val app = context
        Thread({
            try {
                val stream = app.contentResolver.openOutputStream(uri)
                    ?: error("Could not open the file")
                val cachedMesh = File(scanDir, "mesh.ply").takeIf { meshFrozen.get() && it.isFile }
                val count = stream.use { mesh?.writePackage(it, settings.get(), cachedMesh) ?: 0 }
                if (count <= 0) {
                    try {
                        DocumentsContract.deleteDocument(app.contentResolver, uri)
                    } catch (_: Exception) {
                    }
                    publish { it.copy(saving = false, saveLine = "Nothing to save") }
                    return@Thread
                }
                ScanLibrary.persist(app, uri)
                reviewTarget.set(ReviewTarget(uri, savedHere = true))
                val mesh = File(scanDir, "mesh.ply")
                if (meshFrozen.get() && mesh.isFile) mesh.copyTo(meshSidecar(uri), overwrite = true)
                val name = ScanLibrary.displayName(app, uri)
                ScanLibrary.remember(app, uri, name, count)
                publish { it.copy(saving = false, saveLine = "Saved $count frames", framesOnDisk = true) }
            } catch (error: Exception) {
                Log.e(TAG, "save package", error)
                publish { it.copy(saving = false, saveLine = error.message ?: "Save failed") }
            }
        }, "scan-save").start()
    }

    /**
     * Pauses live synchronization, restores keyframes and tries the newest available review mesh
     * before rebuilding. Invokes [onReady] on the main thread with the outcome.
     */
    fun loadPackage(uri: Uri, onReady: (Boolean) -> Unit) {
        val restorePhase = ui.phase
        scanning.set(false)
        reviewTarget.set(ReviewTarget(uri, savedHere = false))
        meshFrozen.set(false)
        mesh?.setTracking(false)
        publish { it.copy(phase = "refining", refineDetail = "Loading", refineProgress = 0.2f, saveLine = "") }
        val app = context
        Thread({
            try {
                val count = mesh?.restore(rebuildMesh = false) { accept ->
                    ScanPackage.read(app, uri, { header ->
                        val tuned = settings.get().copy(voxelCm = header.voxelCm)
                        settings.set(tuned)
                        mesh?.replaceSettings(tuned)
                    }, accept)
                } ?: 0
                val depth = settings.get().depthMeters
                val cached = listOf(ScanPackage.cachedMesh(app), meshSidecar(uri))
                    .filter { it.isFile && it.length() > 16 }
                    .maxByOrNull { it.lastModified() }
                val shown = cached != null && preview?.loadMesh(cached.absolutePath, depth) == true
                val beside = File(scanDir, "mesh.ply")
                if (shown) {
                    volumeConfigured.set(true)
                    meshFrozen.set(true)
                    scanDir.mkdirs()
                    cached.copyTo(beside, overwrite = true)
                } else {
                    beside.delete()
                    mesh?.rebuild(settings.get().reviewVoxelCm)
                }
                ScanLibrary.persist(app, uri)
                ScanLibrary.remember(app, uri, ScanLibrary.displayName(app, uri), count)
                publish {
                    it.copy(
                        phase = "review",
                        framesOnDisk = count > 0,
                        refineDetail = "Loaded $count frames",
                        refineProgress = 1f,
                        saveLine = "",
                    )
                }
                main.post { onReady(true) }
            } catch (error: Throwable) {
                Log.e(TAG, "load package", error)
                publish {
                    it.copy(
                        phase = if (restorePhase == "review") "review" else "idle",
                        refineDetail = if (restorePhase == "review") it.refineDetail else "",
                        refineProgress = if (restorePhase == "review") it.refineProgress else 0f,
                        framesOnDisk = it.framesOnDisk,
                        saveLine = error.message ?: "Load failed",
                    )
                }
                main.post { onReady(false) }
            }
        }, "scan-load").start()
    }

    /** Updates the frontier display preference and the attached preview. */
    fun setFrontier(enabled: Boolean) {
        frontierOn.set(enabled)
        preview?.setFrontier(enabled)
        saveSettings()
    }

    /** Toggles diagnostic dumps of frames submitted for mesh integration. */
    fun setRecording(enabled: Boolean) {
        recordFrames.set(enabled)
        mesh?.setRecording(enabled)
    }

    /** Number of diagnostic frame records written by the active mesh worker. */
    fun recordedCount(): Int = mesh?.recordedCount() ?: 0

    /** Selects the native preview mode and resets pose locking on return to color. */
    fun setPreviewKind(kind: Int) {
        val previous = previewKind.getAndSet(kind)
        if (kind == 0 && previous != 0) colorLockedToPose.set(false)
        preview?.setMode(kind)
    }

    /** Submits a row-major camera-to-world pose and intrinsics in pixels for the review camera. */
    fun setView(pose: FloatArray, fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        preview?.setView(pose, fx, fy, cx, cy, width, height)
    }

    /** Stops scanning, clears working frames and restarts tracking with the new settings. */
    fun applyScan(next: ScanSettings) {
        scanning.set(false)
        settings.set(next)
        saveSettings()
        mesh?.apply(next)
        trackerRef?.updateTuning(next.tuning())
        preview?.meshConfigure(next.voxelCm / 100f, next.depthMeters)
        publish {
            it.copy(phase = "idle", refineDetail = "", refineProgress = 0f, framesOnDisk = false, saveLine = "")
        }
    }

    /** Requests a pipeline restart when [label] identifies an available stream combination. */
    fun selectProfile(label: String) {
        if (catalog.none { it.label == label }) return
        wantedLabel.set(label)
        streaming.set(false)
    }

    /** Asks the capture worker to save a snapshot on a subsequent frame. */
    fun requestSnapshot() {
        snapshot.set(true)
    }

    /**
     * Enters live scanning. With [wipe], invalidates the previous review and resets working data
     * first.
     */
    fun beginScan(wipe: Boolean) {
        if (wipe) {
            reviewTarget.set(null)
            meshFrozen.set(false)
            applyScan(settings.get())
            publish { it.copy(framesOnDisk = false, saveLine = "", refineDetail = "") }
        }
        scanning.set(true)
        publish { it.copy(phase = "scanning", refineDetail = "", refineProgress = 0f) }
    }

    /** Persists loop and voxel options. Changing options during review schedules a mesh rebuild. */
    fun updateRefine(closeLoops: Boolean, reviewVoxelCm: Int) {
        val next = settings.get().copy(closeLoops = closeLoops, reviewVoxelCm = reviewVoxelCm)
        settings.set(next)
        mesh?.replaceSettings(next)
        saveSettings()
        if (ui.phase == "review") {
            meshFrozen.set(false)
            mesh?.rebuild(reviewVoxelCm)
        }
    }

    /**
     * Returns false if no scan is active. Otherwise starts an asynchronous map refinement and
     * leaves mapping paused for review.
     */
    fun stopAndRefine(): Boolean {
        if (!scanning.getAndSet(false)) return false
        meshFrozen.set(false)
        val searchLoops = settings.get().closeLoops
        mesh?.setTracking(false)
        publish { it.copy(phase = "refining", refineDetail = "Queue", refineProgress = 0.05f) }
        Thread({
            val saved = mesh?.saveScan(scanDir) ?: 0
            publish { it.copy(framesOnDisk = saved > 0, saveLine = "$saved keyframes saved") }
            waitForMapper()
            publish { it.copy(refineDetail = "Local BA", refineProgress = 0.2f) }
            try {
                trackerRef?.freezeMapping()
                trackerRef?.localBundleAdjust { done, total ->
                    val span = if (total <= 0) 0.5f else 0.2f + 0.45f * done / total
                    publish { it.copy(refineDetail = "Local BA $done / $total", refineProgress = span) }
                }
                var found = 0
                if (searchLoops) {
                    publish { it.copy(refineDetail = "Loops", refineProgress = 0.7f) }
                    found = trackerRef?.searchLoops { done, total ->
                        val span = if (total <= 0) 0.9f else 0.7f + 0.2f * done / total
                        publish { it.copy(refineDetail = "Loops $done / $total", refineProgress = span) }
                    } ?: 0
                }
                publish { it.copy(refineDetail = "Mesh", refineProgress = 0.95f) }
                mesh?.rebuild(settings.get().reviewVoxelCm)
                val detail = when {
                    !searchLoops -> "Loops off"
                    found > 0 -> "Closed $found loops"
                    else -> "No loop accepted"
                }
                publish { it.copy(phase = "review", refineDetail = detail, refineProgress = 1f) }
            } catch (error: Exception) {
                Log.e(TAG, "refine", error)
                publish {
                    it.copy(
                        phase = "review",
                        refineDetail = error.message?.lineSequence()?.firstOrNull() ?: "Refine failed",
                        refineProgress = 1f,
                    )
                }
            }
        }, "pose-refine").start()
        return true
    }

    /**
     * Requests cancellation at the next progress callback while the solution can still be
     * discarded.
     */
    fun cancelRgbdOptimization() {
        if (ui.canCancelRgbd) cancelRgbd.set(true)
    }

    /**
     * Refines full RGB-D keyframes from review on a worker. Once poses are committed, invalidates
     * the previous mesh before rebuilding at review resolution.
     */
    fun optimizeRgbd() {
        if (ui.phase != "review" || ui.saving || !ui.framesOnDisk) return
        val source = mesh ?: return
        val scan = settings.get()
        cancelRgbd.set(false)
        publish {
            it.copy(
                phase = "refining",
                refineDetail = "Preparing RGB-D",
                refineProgress = 0f,
                canCancelRgbd = true,
                saveLine = "",
            )
        }
        Thread({
            val detail = try {
                synchronized(meshCacheGate) {
                    val result = source.optimizeRgbd(
                        loops = scan.closeLoops,
                        loadAsset = { path -> context.assets.open(path).use { it.readBytes() } },
                    ) { stage, progress ->
                        check(alive.get() && source === mesh && !cancelRgbd.get()) { "RGB-D canceled" }
                        publish { it.copy(refineDetail = stage, refineProgress = progress, canCancelRgbd = progress < .95f) }
                    }
                    // Old geometry must never seed training or be attached to a newly saved scan.
                    reviewTarget.set(null)
                    meshFrozen.set(false)
                    File(scanDir, "mesh.ply").delete()
                    // Drain all upserts before the UI polls the pending chunk count.
                    check(source.rebuild(scan.reviewVoxelCm) && VkPreview.onGpu(false) { _, handle -> handle != 0L }) {
                        "Poses updated, mesh preview unavailable"
                    }
                    Log.i(TAG, "RGB-D pairs=${result.pairs} distant=${result.distant} checked=${result.checked}")
                    val sample = if (result.checked > 0) "${result.checked} test pairs" else "${result.pairs} fit pairs"
                    String.format(Locale.US, "RGB-D %.2f → %.2f cm · %s", result.beforeCm, result.afterCm, sample)
                }
            } catch (error: Exception) {
                if (!cancelRgbd.get()) Log.e(TAG, "RGB-D refinement", error)
                error.message?.lineSequence()?.firstOrNull() ?: "RGB-D failed"
            } catch (error: LinkageError) {
                Log.e(TAG, "RGB-D library", error)
                "RGB-D library unavailable"
            }
            if (alive.get() && source === mesh) {
                publish { it.copy(phase = "review", refineDetail = detail, refineProgress = 1f, canCancelRgbd = false) }
            }
        }, "rgbd-refine").start()
    }

    /** Validates and persists training options while preserving the active capture settings. */
    fun setSplatting(config: ScanSettings) {
        val current = settings.get()
        val share = config.validationPercent
        val next = current.copy(
            epochs = config.epochs.coerceIn(1, 500),
            validation = config.validation,
            validationPercent = if (share == 8 || share == 10) share else 5,
            validationEvery = config.validationEvery.coerceIn(1, 50),
            gaussBudget = config.gaussBudget.coerceIn(100_000, 5_000_000),
            videoSeconds = config.videoSeconds.coerceIn(1, 30),
            densifyInterval = config.densifyInterval.coerceIn(1, 100_000),
            gradThreshold = config.gradThreshold.takeIf { it.isFinite() && it >= 0f } ?: current.gradThreshold,
            filterRedundantFrames = config.filterRedundantFrames,
            longSplatTraining = config.longSplatTraining,
        )
        settings.set(next)
        mesh?.replaceSettings(next)
        saveSettings()
    }

    /**
     * Caches the finished review mesh locally. Only a package created by this session is
     * eligible for an in-place update. Success refers to the local cache.
     */
    fun cacheReviewMesh(): Boolean {
        if (meshFrozen.get()) return true
        synchronized(meshCacheGate) {
            if (ui.phase != "review") return false
            if (meshFrozen.get()) return true
            val target = reviewTarget.get()
            scanDir.mkdirs()
            val tmp = File(scanDir, "mesh.ply.tmp")
            val ok = preview?.saveMesh(tmp.absolutePath) == true && tmp.length() > 16
            if (!ok) {
                tmp.delete()
                meshFrozen.set(false)
                Log.e(TAG, "mesh cache was not written")
                return false
            }
            val dest = File(scanDir, "mesh.ply")
            if (dest.exists() && !dest.delete()) Log.e(TAG, "mesh cache replace failed")
            if (!tmp.renameTo(dest)) {
                meshFrozen.set(false)
                Log.e(TAG, "mesh cache rename failed")
                return false
            }
            if (target !== reviewTarget.get() || ui.phase != "review") return false
            meshFrozen.set(true)
            if (target != null) dest.copyTo(meshSidecar(target.uri), overwrite = true)
            Log.i(TAG, "mesh cache ${dest.length()} bytes")
            main.post { Toast.makeText(context, "Mesh saved", Toast.LENGTH_SHORT).show() }
            // Imported packages are read-only sources. Only append to a file created via Save.
            if (target?.savedHere == true) {
                try {
                    ScanPackage.attachMesh(context, target.uri, dest)
                } catch (error: Exception) {
                    Log.w(TAG, "package mesh: ${error.message}")
                }
            }
            return true
        }
    }

    private fun meshSidecar(uri: Uri): File {
        val digest = MessageDigest.getInstance("SHA-256").digest(uri.toString().toByteArray())
        val name = digest.take(8).joinToString("") { "%02x".format(it) }
        val dir = File(context.getExternalFilesDir(null), "mesh-cache")
        dir.mkdirs()
        return File(dir, "$name.ply")
    }

    private fun settingsFile(): File = File(context.filesDir, "scan-settings.json")

    private fun loadSettings() {
        val file = settingsFile()
        if (!file.isFile) return
        try {
            val json = org.json.JSONObject(file.readText())
            val percent = json.optInt("validationPercent", 5)
            settings.set(
                ScanSettings(
                    voxelCm = json.optInt("voxelCm", 8),
                    integrateWidth = json.optInt("integrateWidth", 160),
                    minSize = json.optInt("minSize", 500),
                    pyramidLevels = json.optInt("pyramidLevels", 6),
                    depthMeters = json.optDouble("depthMeters", 6.0).toFloat(),
                    neuralRecovery = json.optBoolean("neuralRecovery", true),
                    reviewVoxelCm = json.optInt("reviewVoxelCm", 8),
                    closeLoops = json.optBoolean("closeLoops", true),
                    epochs = json.optInt("epochs", 100).coerceIn(1, 500),
                    validation = json.optBoolean("validation", true),
                    validationPercent = if (percent == 8 || percent == 10) percent else 5,
                    validationEvery = json.optInt("validationEvery", 5).coerceAtLeast(1),
                    gaussBudget = json.optInt("gaussBudget", 3_000_000).coerceIn(100_000, 5_000_000),
                    videoSeconds = json.optInt("videoSeconds", 10).coerceIn(1, 30),
                    densifyInterval = json.optInt("densifyInterval", 100).coerceIn(1, 100_000),
                    gradThreshold = json.optDouble("gradThreshold", 2e-4).toFloat().let { value ->
                        if (value.isFinite() && value >= 0f) value else 2e-4f
                    },
                    filterRedundantFrames = json.optBoolean("filterRedundantFrames", true),
                    longSplatTraining = json.optBoolean("longSplatTraining", true),
                ),
            )
            frontierOn.set(json.optBoolean("frontier", false))
        } catch (error: Exception) {
            Log.w(TAG, "settings: ${error.message}")
        }
    }

    private fun saveSettings() {
        val scan = settings.get()
        val json = org.json.JSONObject()
        json.put("voxelCm", scan.voxelCm)
        json.put("integrateWidth", scan.integrateWidth)
        json.put("minSize", scan.minSize)
        json.put("pyramidLevels", scan.pyramidLevels)
        json.put("depthMeters", scan.depthMeters.toDouble())
        json.put("neuralRecovery", scan.neuralRecovery)
        json.put("reviewVoxelCm", scan.reviewVoxelCm)
        json.put("closeLoops", scan.closeLoops)
        json.put("epochs", scan.epochs)
        json.put("validation", scan.validation)
        json.put("validationPercent", scan.validationPercent)
        json.put("validationEvery", scan.validationEvery)
        json.put("gaussBudget", scan.gaussBudget)
        json.put("videoSeconds", scan.videoSeconds)
        json.put("densifyInterval", scan.densifyInterval)
        json.put("gradThreshold", scan.gradThreshold.toDouble())
        json.put("filterRedundantFrames", scan.filterRedundantFrames)
        json.put("longSplatTraining", scan.longSplatTraining)
        json.put("frontier", frontierOn.get())
        try {
            settingsFile().writeText(json.toString())
        } catch (error: Exception) {
            Log.w(TAG, "settings write: ${error.message}")
        }
    }

    /** Releases temporary capture data once training has independent copies. */
    fun releaseTrainingSources() {
        mesh?.releaseTrainingSources()
    }

    /**
     * Captures a native mesh seed and exports independent training views into [dir].
     * On success the camera is stopped and the volume released. Resume with [resumeAfterSplat].
     */
    fun beginSplatting(dir: File, config: ScanSettings): SplatPrepared {
        val cap = if (config.longSplatTraining) SplatTrainingPlan.LONG_BUDGET else config.gaussBudget
        val collectCoverage = config.filterRedundantFrames
        val meshFile = File(scanDir, "mesh.ply")
        val haveSeed =
            (meshFrozen.get() && meshFile.isFile && meshFile.length() > 16 &&
                preview?.captureSeedFromFile(meshFile.absolutePath, cap, collectCoverage) == true) ||
                preview?.captureSeed(cap, collectCoverage) == true
        if (!haveSeed) error("The mesh could not be read")
        val frames = mesh?.exportTraining(dir) ?: error("No scan to train")
        if (frames.isEmpty()) error("No full frames to train")
        val seeded = preview?.seedVoxel() ?: 0f
        haltCapture()
        preview?.dropMesh()
        val coverage = if (collectCoverage) preview?.takeSeedCoverage() else null
        volumeConfigured.set(false)
        publish { it.copy(phase = "idle", framesOnDisk = false, saveLine = "", refineDetail = "") }
        val voxel = if (seeded > 1e-4f) seeded else config.reviewVoxelCm / 100f
        return SplatPrepared(voxel, frames, coverage)
    }

    /** Returns to idle and restarts the camera and volume if capture was suspended. */
    fun resumeAfterSplat() {
        publish { it.copy(phase = "idle", framesOnDisk = false, saveLine = "", refineDetail = "", refineProgress = 0f) }
        volumeConfigured.set(false)
        if (worker != null) return
        alive.set(true)
        streaming.set(false)
        start()
        val scan = settings.get()
        if (preview?.meshConfigure(scan.voxelCm / 100f, scan.depthMeters) == true) volumeConfigured.set(true)
    }

    private fun haltCapture() {
        alive.set(false)
        streaming.set(false)
        worker?.join(4000)
        worker = null
    }

    /** Resumes live mapping and rebuilds at capture resolution using Stella poses. */
    fun backToScan() {
        try {
            trackerRef?.resumeMapping()
        } catch (error: Exception) {
            Log.e(TAG, "resume", error)
        }
        mesh?.resumeLivePoses()
        scanning.set(true)
        mesh?.rebuild(settings.get().voxelCm)
        publish { it.copy(phase = "scanning", refineDetail = "", refineProgress = 0f) }
    }

    /** Discards working scan state and returns to idle with the current settings. */
    fun resetScan() {
        scanning.set(false)
        applyScan(settings.get())
        publish {
            it.copy(phase = "idle", refineDetail = "", refineProgress = 0f, framesOnDisk = false, saveLine = "")
        }
    }

    /** Waits for the keyframe count to stabilize or for the bounded polling window to expire. */
    private fun waitForMapper() {
        val tracker = trackerRef ?: return
        var last = -1
        var stable = 0
        repeat(40) {
            val count = tracker.copyKeyframes().frames.size
            if (count == last) stable++ else stable = 0
            last = count
            if (stable >= 4) return
            try {
                Thread.sleep(400)
            } catch (_: InterruptedException) {
                return
            }
        }
    }

    /** Initializes RealSense and starts the camera worker if absent. */
    fun start() {
        if (worker != null) return
        RsContext.init(context.applicationContext)
        worker = Thread({ loop() }, "realsense-capture").also { it.start() }
    }

    /**
     * Requests camera shutdown, waits briefly for the worker and shuts down the shared Vulkan
     * engine.
     */
    fun stop() {
        alive.set(false)
        streaming.set(false)
        worker?.join(2000)
        worker = null
        VkPreview.shutdown()
    }

    /** Serializes state changes before posting the resulting snapshot to the main thread. */
    @Synchronized
    private fun publish(transform: (CaptureUi) -> CaptureUi) {
        ui = transform(ui)
        val snapshotUi = ui
        main.post { onUi(snapshotUi) }
    }

    private fun usbStatus(context: Context): UsbStatus {
        val manager = context.getSystemService(Context.USB_SERVICE) as UsbManager
        val devices = manager.deviceList.values.toList()
        if (devices.isEmpty()) {
            return UsbStatus(
                headline = "Device is not connected",
                detail = "Waiting for connection...",
            )
        }
        val lines = devices.joinToString("\n") { device ->
            val access = if (manager.hasPermission(device)) "permission granted" else "no permission"
            val name = device.productName ?: device.deviceName
            "%04X:%04X %s (%s)".format(device.vendorId, device.productId, name, access)
        }
        val intel = devices.filter { it.vendorId == 0x8086 }
        val headline = when {
            intel.isEmpty() -> "USB device found, no RealSense"
            intel.any { manager.hasPermission(it) } -> "RealSense on USB, opening"
            else -> "USB permission required"
        }
        return UsbStatus(headline, lines)
    }

    private fun loop() {
        val tracker = StellaTracker(context) { sample ->
            val pose = sample.pose
            if (scanning.get() && pose != null && sample.state == "tracking") {
                mesh?.setTracking(true)
                mesh?.track(sample.timestampSec, pose)
            } else {
                mesh?.setTracking(false)
            }
            if (pose != null && previewKind.get() == 0) {
                val frame = takePreview(sample.timestampSec)
                val view = preview
                if (frame != null && view != null && view.submitPoseFrame(
                        frame.data,
                        frame.width,
                        frame.height,
                        frame.stride,
                        pose,
                        sample.fx,
                        sample.fy,
                        sample.cx,
                        sample.cy,
                        sample.width,
                        sample.height,
                    )
                ) {
                    colorLockedToPose.set(true)
                } else if (frame == null && !loggedPreviewMiss) {
                    loggedPreviewMiss = true
                    Log.i(TAG, "pose has no matching preview frame")
                }
            } else if (pose == null) {
                colorLockedToPose.set(false)
            }
            publish { it.copy(track = sample) }
        }
        val align = Align(StreamType.COLOR)
        val rs = RsContext()
        val listener = object : DeviceListener {
            override fun onDeviceAttach() {
                streaming.set(true)
                publish { it.copy(headline = "Camera connected") }
            }

            override fun onDeviceDetach() {
                streaming.set(false)
                val n = detaches.incrementAndGet()
                publish {
                    it.copy(
                        headline = "Camera disconnected",
                        detachCount = n,
                        fps = 0f,
                        colorBitmap = null,
                    )
                }
            }
        }
        rs.setDevicesChangedCallback(listener)
        trackerRef = tracker
        tracker.updateTuning(settings.get().tuning())
        val files = context.getExternalFilesDir(null)
        val dump = java.io.File(files, "mesh-dump")
        val fullFrames = java.io.File(files, "full-frames")
        val meshSync = MeshSync(tracker::copyKeyframes, { preview }, dump, fullFrames)
        meshSync.setRecording(recordFrames.get())
        mesh = meshSync
        meshSync.start()
        try {
            rs.queryDevices().use { list ->
                if (list.deviceCount > 0) {
                    streaming.set(true)
                }
            }
            while (alive.get()) {
                if (!streaming.get()) {
                    UsbUtilities.grantUsbPermissionIfNeeded(context)
                    val present = rs.queryDevices().use { it.deviceCount > 0 }
                    if (present) {
                        streaming.set(true)
                        continue
                    }
                    val usb = usbStatus(context)
                    publish { it.copy(headline = usb.headline, deviceLine = usb.detail) }
                    Thread.sleep(1000)
                    continue
                }
                try {
                    streamUntilStopped(rs, tracker, align)
                } catch (e: Exception) {
                    Log.e(TAG, "stream failed", e)
                    val line = (e.message ?: "Stream error").lineSequence().first()
                    publish { it.copy(headline = line) }
                    streaming.set(false)
                    Thread.sleep(2000)
                }
            }
        } finally {
            mesh = null
            trackerRef = null
            meshSync.close()
            tracker.close()
            align.close()
            rs.close()
        }
    }

    /** Runs one stream configuration until a stop, profile change or device failure. */
    private fun streamUntilStopped(rs: RsContext, tracker: StellaTracker, align: Align) {
        val pipeline = Pipeline()
        val colorizer = Colorizer()
        try {
            val opened = openPipeline(rs, pipeline, colorizer, align, tracker)
            tracker.configure(opened.camera)
            mesh?.setCamera(opened.camera)
            publish {
                it.copy(
                    headline = "Streaming",
                    deviceLine = opened.deviceLine,
                    streamLine = opened.streamLine,
                )
            }
            var framesInWindow = 0
            var windowStart = System.nanoTime()
            while (alive.get() && streaming.get()) {
                try {
                    val frames = pipeline.waitForFrames(2000)
                    frames.use { set -> consume(set, colorizer, align, tracker) }
                    framesInWindow++
                } catch (e: Exception) {
                    val message = e.message.orEmpty()
                    if (message.contains("arrive", ignoreCase = true) ||
                        message.contains("timeout", ignoreCase = true)
                    ) {
                        continue
                    }
                    throw e
                }
                val now = System.nanoTime()
                if (now - windowStart >= 1_000_000_000L) {
                    val fps = framesInWindow * 1e9f / (now - windowStart)
                    framesInWindow = 0
                    windowStart = now
                    publish { it.copy(fps = fps, detachCount = detaches.get()) }
                }
            }
        } finally {
            tracker.configure(null)
            mesh?.setCamera(null)
            try {
                pipeline.stop()
            } catch (_: Exception) {
            }
            colorizer.close()
            pipeline.close()
        }
    }

    private data class Opened(
        val deviceLine: String,
        val streamLine: String,
        val camera: SlamCamera?,
    )

    private fun openPipeline(
        rs: RsContext,
        pipeline: Pipeline,
        colorizer: Colorizer,
        align: Align,
        tracker: StellaTracker,
    ): Opened {
        val probe = probe(rs)
        val options = catalog(pipeline, probe.modes)
        catalog = options
        Log.i(TAG, "usb=${probe.usb} profiles=${options.joinToString(" | ") { it.label }}")
        if (options.isEmpty()) {
            throw IllegalStateException("Camera did not advertise a depth and color pair")
        }
        loggedLuma = false
        val request = pick(options)
        publish {
            it.copy(
                headline = "Opening ${request.label}",
                profiles = options.map { option -> option.label },
                selectedProfile = request.label,
            )
        }
        try {
            val opened = start(pipeline, request)
            Log.i(TAG, "started ${request.label}")
            val frames = pipeline.waitForFrames(4000)
            frames.use { consume(it, colorizer, align, tracker) }
            Log.i(TAG, "first frame ${request.label}")
            return opened
        } catch (e: Exception) {
            Log.w(TAG, "profile ${request.label} failed: ${e.message}")
            try {
                pipeline.stop()
            } catch (_: Exception) {
            }
            throw IllegalStateException("${request.label}: ${e.message ?: "no frames"}")
        }
    }

    private fun pick(options: List<StreamRequest>): StreamRequest {
        val want = wantedLabel.get()
        return options.find { it.label == want } ?: options.first()
    }

    private data class Probe(val modes: List<VideoMode>, val usb: String)

    private fun probe(rs: RsContext): Probe {
        val modes = mutableListOf<VideoMode>()
        var usb = ""
        rs.queryDevices().use { list ->
            if (list.deviceCount == 0) return Probe(modes, usb)
            val device = list.createDevice(0) ?: return Probe(modes, usb)
            device.use {
                if (device.supportsInfo(CameraInfo.USB_TYPE_DESCRIPTOR)) {
                    usb = device.getInfo(CameraInfo.USB_TYPE_DESCRIPTOR)
                }
                for (sensor in device.querySensors()) {
                    modes += modesOf(sensor)
                }
            }
        }
        return Probe(modes, usb)
    }

    private fun modesOf(sensor: Sensor): List<VideoMode> {
        val modes = mutableListOf<VideoMode>()
        for (profile in sensor.streamProfiles) {
            if (!profile.`is`(Extension.VIDEO_PROFILE)) continue
            val video = profile.`as`<VideoStreamProfile>(Extension.VIDEO_PROFILE)
            modes += VideoMode(
                type = profile.type,
                format = profile.format,
                index = profile.index,
                w = video.width,
                h = video.height,
                fps = profile.frameRate,
            )
        }
        return modes
    }

    /**
     * Filters device profile combinations through pipeline resolution before offering them to the
     * UI.
     */
    private fun catalog(pipeline: Pipeline, modes: List<VideoMode>): List<StreamRequest> {
        val depth = modes
            .filter { it.type == StreamType.DEPTH && it.format == StreamFormat.Z16 }
            .distinctBy { listOf(it.index, it.w, it.h, it.fps) }
        val color = colorModes(modes)
        val candidates = candidates(depth, color)
        val resolved = candidates.filter { resolves(pipeline, it) }.distinctBy { it.label }
        Log.i(
            TAG,
            "modes depth=${depth.size} color=${color.size} candidates=${candidates.size} resolved=${resolved.size}",
        )
        return resolved.sortedWith(profileOrder)
    }

    private fun colorModes(modes: List<VideoMode>): List<VideoMode> {
        fun take(formats: Set<StreamFormat>) = modes
            .filter { it.type == StreamType.COLOR && it.format in formats }
            .distinctBy { listOf(it.index, it.format, it.w, it.h, it.fps) }
        val preview = take(setOf(StreamFormat.YUYV, StreamFormat.MJPEG))
        if (preview.isNotEmpty()) return preview
        return take(
            setOf(
                StreamFormat.RGB8,
                StreamFormat.BGR8,
                StreamFormat.RGBA8,
                StreamFormat.BGRA8,
                StreamFormat.UYVY,
            ),
        )
    }

    private fun candidates(depth: List<VideoMode>, color: List<VideoMode>): List<StreamRequest> {
        if (depth.isEmpty()) return color.map { requestFor(null, it) }
        val requests = mutableListOf<StreamRequest>()
        val pairedDepth = mutableSetOf<VideoMode>()
        val pairedColor = mutableSetOf<VideoMode>()
        for (d in depth) {
            for (c in color) {
                if (d.w == c.w && d.h == c.h && d.fps == c.fps) {
                    requests += requestFor(d, c)
                    pairedDepth += d
                    pairedColor += c
                }
            }
        }
        for (d in depth) {
            val nearest = color
                .filter { it.fps == d.fps && (it.w != d.w || it.h != d.h) }
                .minWithOrNull(compareBy({ pixelDistance(it, d) }, { formatRank(it.format) }))
                ?: continue
            requests += requestFor(d, nearest)
            pairedDepth += d
            pairedColor += nearest
        }
        for (c in color) {
            if (c in pairedColor) continue
            val nearest = depth
                .filter { it.fps == c.fps }
                .minByOrNull { pixelDistance(it, c) }
                ?: continue
            requests += requestFor(nearest, c)
            pairedDepth += nearest
        }
        for (d in depth) {
            if (d !in pairedDepth) requests += requestFor(d, null)
        }
        return requests
    }

    private fun pixelDistance(a: VideoMode, b: VideoMode): Int = kotlin.math.abs(a.w * a.h - b.w * b.h)

    private fun formatRank(format: StreamFormat): Int = when (format) {
        StreamFormat.YUYV -> 0
        StreamFormat.MJPEG -> 1
        else -> 2
    }

    private val profileOrder = compareBy<StreamRequest>(
        { if (!it.colorEnabled || !it.depthEnabled) 1 else 0 },
        { if (it.depthW == it.colorW && it.depthH == it.colorH && it.depthFps == it.colorFps) 0 else 1 },
        { formatRank(it.colorFormat) },
        { if (it.depthW == 640 && it.depthH == 480 && it.depthFps == 30) 0 else 1 },
        { if (it.depthFps == 30) 0 else if (it.depthFps == 15) 1 else 2 },
        { -it.depthFps },
        { -(it.depthW * it.depthH) },
    )

    private fun resolves(pipeline: Pipeline, request: StreamRequest): Boolean {
        return try {
            Config().use { config ->
                if (request.depthEnabled) {
                    config.enableStream(
                        StreamType.DEPTH,
                        request.depthIndex,
                        request.depthW,
                        request.depthH,
                        StreamFormat.Z16,
                        request.depthFps,
                    )
                }
                if (request.colorEnabled) {
                    config.enableStream(
                        StreamType.COLOR,
                        request.colorIndex,
                        request.colorW,
                        request.colorH,
                        request.colorFormat,
                        request.colorFps,
                    )
                }
                config.canResolve(pipeline)
            }
        } catch (e: Exception) {
            Log.w(TAG, "resolve ${request.label}: ${e.message}")
            false
        }
    }

    private fun requestFor(depth: VideoMode?, color: VideoMode?): StreamRequest {
        val formatNote = when (color?.format) {
            null, StreamFormat.YUYV -> ""
            else -> " ${color.format.name}"
        }
        val label = when {
            depth == null && color != null ->
                "color ${color.w}×${color.h} @${color.fps}$formatNote"
            depth != null && color == null ->
                "depth ${depth.w}×${depth.h} @${depth.fps}"
            depth != null && color != null &&
                depth.w == color.w && depth.h == color.h && depth.fps == color.fps ->
                "${depth.w}×${depth.h} @${depth.fps}$formatNote"
            depth != null && color != null ->
                "D ${depth.w}×${depth.h}@${depth.fps} · ${color.w}×${color.h}@${color.fps}$formatNote"
            else -> "empty profile"
        }
        return StreamRequest(
            label = label,
            depthIndex = depth?.index ?: 0,
            depthW = depth?.w ?: 0,
            depthH = depth?.h ?: 0,
            depthFps = depth?.fps ?: 0,
            colorIndex = color?.index ?: 0,
            colorW = color?.w ?: 0,
            colorH = color?.h ?: 0,
            colorFps = color?.fps ?: 0,
            colorFormat = color?.format ?: StreamFormat.ANY,
            depthEnabled = depth != null,
            colorEnabled = color != null,
        )
    }

    private fun start(pipeline: Pipeline, request: StreamRequest): Opened {
        Config().use { config ->
            if (request.depthEnabled) {
                config.enableStream(
                    StreamType.DEPTH,
                    request.depthIndex,
                    request.depthW,
                    request.depthH,
                    StreamFormat.Z16,
                    request.depthFps,
                )
            }
            if (request.colorEnabled) {
                config.enableStream(
                    StreamType.COLOR,
                    request.colorIndex,
                    request.colorW,
                    request.colorH,
                    request.colorFormat,
                    request.colorFps,
                )
            }
            pipeline.start(config).use { profile ->
                val device = profile.device
                try {
                    capColorExposure(device)
                    val line = deviceLine(device)
                    val camera = cameraOf(device, request)
                    return Opened(line, request.label, camera)
                } finally {
                    device.close()
                }
            }
        }
    }

    private fun capColorExposure(device: com.intel.realsense.librealsense.Device) {
        for (sensor in device.querySensors()) {
            if (!sensor.`is`(Extension.COLOR_SENSOR)) continue
            try {
                val toggle = com.intel.realsense.librealsense.Option.OPTION_AUTO_EXPOSURE_LIMIT_TOGGLE
                val limit = com.intel.realsense.librealsense.Option.AUTO_EXPOSURE_LIMIT
                if (sensor.supports(toggle)) sensor.setValue(toggle, 1f)
                if (!sensor.supports(limit)) return
                val want = 8000f.coerceIn(sensor.getMinRange(limit), sensor.getMaxRange(limit))
                sensor.setValue(limit, want)
                Log.i(TAG, "color exposure limit ${want.toInt()} us")
            } catch (e: Exception) {
                Log.w(TAG, "exposure limit: ${e.message}")
            }
        }
    }

    private fun cameraOf(
        device: com.intel.realsense.librealsense.Device,
        request: StreamRequest,
    ): SlamCamera? {
        if (!request.depthEnabled || !request.colorEnabled || request.colorFormat != StreamFormat.YUYV) {
            return null
        }
        var factor = 1000.0
        var fx = 0.0
        var fy = 0.0
        var cx = 0.0
        var cy = 0.0
        var k1 = 0.0
        var k2 = 0.0
        var p1 = 0.0
        var p2 = 0.0
        var k3 = 0.0
        var note = "pinhole"
        var found = false
        for (sensor in device.querySensors()) {
            if (sensor.`is`(Extension.DEPTH_SENSOR)) {
                try {
                    val scale = sensor.`as`<DepthSensor>(Extension.DEPTH_SENSOR).depthScale
                    if (scale > 1e-9f) factor = 1.0 / scale.toDouble()
                } catch (e: Exception) {
                    Log.w(TAG, "depth scale: ${e.message}")
                }
            }
            val profiles = sensor.activeStreams.ifEmpty { sensor.streamProfiles }
            for (profile in profiles) {
                if (profile.type != StreamType.COLOR || profile.format != StreamFormat.YUYV) continue
                if (!profile.`is`(Extension.VIDEO_PROFILE)) continue
                val video = profile.`as`<VideoStreamProfile>(Extension.VIDEO_PROFILE)
                if (video.width != request.colorW || video.height != request.colorH) continue
                try {
                    val intrinsic = video.intrinsic
                    fx = intrinsic.fx.toDouble()
                    fy = intrinsic.fy.toDouble()
                    cx = intrinsic.ppx.toDouble()
                    cy = intrinsic.ppy.toDouble()
                    val coeffs = intrinsic.coeffs ?: FloatArray(5)
                    val model = intrinsic.model
                    if (model == DistortionType.BROWN_CONRADY) {
                        k1 = coeffs.getOrElse(0) { 0f }.toDouble()
                        k2 = coeffs.getOrElse(1) { 0f }.toDouble()
                        p1 = coeffs.getOrElse(2) { 0f }.toDouble()
                        p2 = coeffs.getOrElse(3) { 0f }.toDouble()
                        k3 = coeffs.getOrElse(4) { 0f }.toDouble()
                        note = "brown"
                    } else {
                        note = "pinhole, $model is not the OpenCV model"
                    }
                    found = fx > 0.0 && fy > 0.0
                    Log.i(TAG, "intrinsic fx=$fx fy=$fy cx=$cx cy=$cy model=$model factor=$factor $note")
                } catch (e: Exception) {
                    Log.w(TAG, "intrinsic: ${e.message}")
                }
            }
        }
        if (!found) return null
        return SlamCamera(
            w = request.colorW,
            h = request.colorH,
            fps = request.colorFps,
            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,
            k1 = k1,
            k2 = k2,
            p1 = p1,
            p2 = p2,
            k3 = k3,
            depthFactor = factor,
            note = note,
        )
    }

    private fun deviceLine(device: com.intel.realsense.librealsense.Device): String {
        fun info(which: CameraInfo): String =
            if (device.supportsInfo(which)) device.getInfo(which) else "—"
        return "${info(CameraInfo.NAME)}  fw ${info(CameraInfo.FIRMWARE_VERSION)}  USB ${info(CameraInfo.USB_TYPE_DESCRIPTOR)}"
    }

    /**
     * Routes a frameset to preview, snapshot capture and tracking according to current session
     * state.
     */
    private fun consume(frames: FrameSet, colorizer: Colorizer, align: Align, tracker: StellaTracker) {
        val color = frames.first(StreamType.COLOR)
        val depth = frames.first(StreamType.DEPTH, StreamFormat.Z16)
        try {
            if (color != null && color.`is`(Extension.VIDEO_FRAME)) {
                val video = color.`as`<VideoFrame>(Extension.VIDEO_FRAME)
                val format = color.profile.use { it.format }
                val now = System.nanoTime()
                val kind = previewKind.get()
                val wantPreview = format == StreamFormat.YUYV && kind == 0 &&
                    !colorLockedToPose.get() && now >= nextColorPreviewNs
                val wantSnapshot = snapshot.get()
                val raw = if (wantPreview || wantSnapshot || format != StreamFormat.YUYV) {
                    ByteArray(color.dataSize).also { color.getData(it) }
                } else {
                    null
                }
                if (format == StreamFormat.YUYV) {
                    if (raw != null && wantPreview) {
                        if (!loggedLuma) {
                            loggedLuma = true
                            logLuma(raw, video.stride, video.height)
                        }
                        nextColorPreviewNs = now + 66_000_000L
                        preview?.submitYuyv(raw, video.width, video.height, video.stride)
                    }
                    if (depth != null && scanning.get() && tracker.wantsFrame()) {
                        offerAligned(frames, align, tracker)
                    }
                }
                val line = "color ${video.width}×${video.height} $format   depth ${depthSize(depth)}"
                if (ui.streamLine != line) {
                    val bitmap = if (format == StreamFormat.MJPEG && raw != null) {
                        BitmapFactory.decodeByteArray(raw, 0, raw.size)
                    } else {
                        null
                    }
                    publish { it.copy(streamLine = line, colorBitmap = bitmap) }
                }
                if (raw != null && snapshot.compareAndSet(true, false)) {
                    val depthBytes = depth?.let {
                        ByteArray(it.dataSize).also { buf -> it.getData(buf) }
                    }
                    val jpeg = when (format) {
                        StreamFormat.MJPEG -> trimJpeg(raw)
                        StreamFormat.YUYV -> encodeJpeg(yuyvToBitmap(raw, video.width, video.height, video.stride))
                        else -> ByteArray(0)
                    }
                    val note = buildString {
                        appendLine(ui.deviceLine)
                        appendLine(ui.streamLine)
                        appendLine("color_format=$format")
                        appendLine("color_bytes=${raw.size}")
                        appendLine("depth_bytes=${depthBytes?.size ?: 0}")
                        appendLine("timestamp_ms=${color.timestamp}")
                        appendLine("frame=${color.number}")
                    }
                    val saved = saveCapture(context, jpeg, depthBytes, note)
                    publish { it.copy(saveLine = saved) }
                }
            }
            if (depth != null && preview != null && previewKind.get() == 1 && System.nanoTime() >= nextDepthPreviewNs) {
                nextDepthPreviewNs = System.nanoTime() + 125_000_000L
                val colored = depth.applyFilter(colorizer)
                try {
                    if (colored.`is`(Extension.VIDEO_FRAME)) {
                        val video = colored.`as`<VideoFrame>(Extension.VIDEO_FRAME)
                        val format = video.profile.use { it.format.value() }
                        val raw = ByteArray(colored.dataSize)
                        colored.getData(raw)
                        preview?.submitRgb(raw, video.width, video.height, video.stride, format)
                    }
                } finally {
                    colored.close()
                }
            }
        } finally {
            color?.close()
            depth?.close()
        }
    }

    /** Buffered color frame keyed by capture time for matching with a delayed pose. */
    private class PreviewColor(
        val timestampSec: Double,
        val data: ByteArray,
        val width: Int,
        val height: Int,
        val stride: Int,
    )

    private fun rememberPreview(timestampSec: Double, data: ByteArray, width: Int, height: Int, stride: Int) {
        synchronized(previewColorLock) {
            previewColors.addLast(PreviewColor(timestampSec, data, width, height, stride))
            while (previewColors.size > 8) previewColors.removeAt(0)
        }
    }

    /**
     * Finds a buffered color image for the delayed tracking pose, preferring an exact timestamp and
     * allowing a gap of less than 50 ms.
     */
    private fun takePreview(timestampSec: Double): PreviewColor? {
        synchronized(previewColorLock) {
            if (previewColors.isEmpty()) return null
            val bits = java.lang.Double.doubleToRawLongBits(timestampSec)
            var index = previewColors.indexOfFirst {
                java.lang.Double.doubleToRawLongBits(it.timestampSec) == bits
            }
            if (index < 0) {
                var best = -1
                var bestDt = 0.05
                previewColors.forEachIndexed { i, frame ->
                    val dt = kotlin.math.abs(frame.timestampSec - timestampSec)
                    if (dt < bestDt) {
                        bestDt = dt
                        best = i
                    }
                }
                index = best
            }
            if (index < 0) return null
            val frame = previewColors[index]
            repeat(index + 1) { previewColors.removeAt(0) }
            return frame
        }
    }

    /** Submits aligned frame data for tracking and mesh synchronization using the same capture time. */
    private fun offerAligned(frames: FrameSet, align: Align, tracker: StellaTracker) {
        var aligned: FrameSet? = null
        var ownsAligned = false
        var color: com.intel.realsense.librealsense.Frame? = null
        var depth: com.intel.realsense.librealsense.Frame? = null
        try {
            aligned = align.process(frames)
            ownsAligned = aligned !== frames
            val colorFrame = aligned.first(StreamType.COLOR, StreamFormat.YUYV)
            val depthFrame = aligned.first(StreamType.DEPTH, StreamFormat.Z16)
            color = colorFrame
            depth = depthFrame
            if (colorFrame == null || depthFrame == null) return
            if (!colorFrame.`is`(Extension.VIDEO_FRAME) || !depthFrame.`is`(Extension.VIDEO_FRAME)) return
            val colorVideo = colorFrame.`as`<VideoFrame>(Extension.VIDEO_FRAME)
            val depthVideo = depthFrame.`as`<VideoFrame>(Extension.VIDEO_FRAME)
            if (colorVideo.width != depthVideo.width || colorVideo.height != depthVideo.height) return
            val colorBytes = ByteArray(colorFrame.dataSize)
            val depthBytes = ByteArray(depthFrame.dataSize)
            colorFrame.getData(colorBytes)
            depthFrame.getData(depthBytes)
            val timestampSec = colorFrame.timestamp / 1000.0
            rememberPreview(timestampSec, colorBytes, colorVideo.width, colorVideo.height, colorVideo.stride)
            mesh?.note(
                timestampSec = timestampSec,
                color = colorBytes,
                colorStride = colorVideo.stride,
                depth = depthBytes,
                depthStride = depthVideo.stride,
                width = colorVideo.width,
                height = colorVideo.height,
            )
            tracker.offer(
                color = colorBytes,
                width = colorVideo.width,
                height = colorVideo.height,
                stride = colorVideo.stride,
                depth = depthBytes,
                depthW = depthVideo.width,
                depthH = depthVideo.height,
                depthStride = depthVideo.stride,
                timestampSec = timestampSec,
            )
        } catch (e: Exception) {
            Log.w(TAG, "align: ${e.message}")
        } finally {
            color?.close()
            depth?.close()
            if (ownsAligned) aligned?.close()
        }
    }

    private fun logLuma(raw: ByteArray, stride: Int, height: Int) {
        val rowBytes = if (stride >= 2) stride else 2
        val limit = minOf(raw.size, rowBytes * height)
        var minY = 255
        var maxY = 0
        var sum = 0L
        var count = 0
        var i = 0
        while (i + 3 < limit) {
            val y0 = raw[i].toInt() and 0xff
            if (y0 < minY) minY = y0
            if (y0 > maxY) maxY = y0
            sum += y0
            count++
            i += 4
        }
        val mean = if (count == 0) 0 else sum / count
        Log.i(TAG, "Y $minY..$maxY mean=$mean bytes=${raw.size} stride=$stride")
    }

    private fun depthSize(depth: com.intel.realsense.librealsense.Frame?): String {
        if (depth == null || !depth.`is`(Extension.VIDEO_FRAME)) return "none"
        val video = depth.`as`<VideoFrame>(Extension.VIDEO_FRAME)
        return "${video.width}×${video.height} Z16"
    }

    private fun yuyvToBitmap(data: ByteArray, width: Int, height: Int, stride: Int): Bitmap {
        val pixels = IntArray(width * height)
        val rowBytes = if (stride >= width * 2) stride else width * 2
        for (y in 0 until height) {
            var src = y * rowBytes
            val row = y * width
            var x = 0
            while (x + 1 < width && src + 3 < data.size) {
                val y0 = data[src].toInt() and 0xff
                val u = data[src + 1].toInt() and 0xff
                val y1 = data[src + 2].toInt() and 0xff
                val v = data[src + 3].toInt() and 0xff
                pixels[row + x] = yuvToArgb(y0, u, v)
                pixels[row + x + 1] = yuvToArgb(y1, u, v)
                src += 4
                x += 2
            }
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private fun yuvToArgb(y: Int, u: Int, v: Int): Int {
        val c = y - 16
        val d = u - 128
        val e = v - 128
        val r = (298 * c + 409 * e + 128) shr 8
        val g = (298 * c - 100 * d - 208 * e + 128) shr 8
        val b = (298 * c + 516 * d + 128) shr 8
        return (0xff shl 24) or
            (r.coerceIn(0, 255) shl 16) or
            (g.coerceIn(0, 255) shl 8) or
            b.coerceIn(0, 255)
    }

    private fun encodeJpeg(bitmap: Bitmap): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 90, out)
        return out.toByteArray()
    }

    companion object {
        private const val TAG = "pocket-capture"

        /** Removes trailing data after the JPEG end marker when present. */
        fun trimJpeg(data: ByteArray): ByteArray {
            var end = data.size - 1
            while (end > 1) {
                if (data[end - 1] == 0xFF.toByte() && data[end] == 0xD9.toByte()) {
                    return if (end == data.size - 1) data else data.copyOf(end + 1)
                }
                end--
            }
            return data
        }

        /**
         * Saves a JPEG and optional depth data through the storage API available on this Android
         * version.
         */
        fun saveCapture(context: Context, jpeg: ByteArray, depth: ByteArray?, note: String): String {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
            return try {
                if (Build.VERSION.SDK_INT >= 29) {
                    saveViaMediaStore(context, stamp, jpeg, depth, note)
                } else {
                    saveViaFiles(context, stamp, jpeg, depth, note)
                }
            } catch (e: Exception) {
                Log.w(TAG, "mediastore failed, writing app dir", e)
                saveViaFiles(context, stamp, jpeg, depth, note)
            }
        }

        private fun saveViaMediaStore(
            context: Context,
            stamp: String,
            jpeg: ByteArray,
            depth: ByteArray?,
            note: String,
        ): String {
            val relative = "Android/media/${context.packageName}/captures"
            writeStore(context, "$stamp.jpg", "image/jpeg", relative, jpeg)
            if (depth != null) {
                writeStore(context, "$stamp.z16", "application/octet-stream", relative, depth)
            }
            writeStore(context, "$stamp.txt", "text/plain", relative, note.toByteArray())
            return "Saved $stamp"
        }

        private fun writeStore(
            context: Context,
            name: String,
            mime: String,
            relative: String,
            bytes: ByteArray,
        ) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, relative)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val collection = MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val uri = context.contentResolver.insert(collection, values)
                ?: error("MediaStore rejected $name")
            context.contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
                ?: error("No output stream for $name")
            values.clear()
            values.put(MediaStore.MediaColumns.IS_PENDING, 0)
            context.contentResolver.update(uri, values, null, null)
        }

        private fun saveViaFiles(
            context: Context,
            stamp: String,
            jpeg: ByteArray,
            depth: ByteArray?,
            note: String,
        ): String {
            val media = context.externalMediaDirs.firstOrNull()
            val dir = if (media != null) {
                File(media, "captures")
            } else {
                File(
                    context.getExternalFilesDir(Environment.DIRECTORY_PICTURES),
                    "captures",
                )
            }
            dir.mkdirs()
            File(dir, "$stamp.jpg").writeBytes(jpeg)
            if (depth != null) File(dir, "$stamp.z16").writeBytes(depth)
            File(dir, "$stamp.txt").writeText(note)
            return "Saved ${dir.name}/$stamp"
        }
    }
}
