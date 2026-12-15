package com.pocketscanner.capture

import android.util.Log
import androidx.annotation.Keep

/** Single-use, worker-thread session. Full-size images never accumulate on the Java heap. */
@Keep
internal class RgbdRefiner(
    loadAsset: (String) -> ByteArray,
    private val onProgress: (String, Float) -> Unit,
) : AutoCloseable {
    /**
     * One row-major camera-to-world matrix per input frame in insertion order. Median errors in
     * centimetres use held-out pairs when [checked] is positive and fit pairs otherwise.
     */
    class Result(val poses: FloatArray, stats: FloatArray) {
        val pairs = stats[0].toInt()
        val distant = stats[1].toInt()
        val checked = stats[2].toInt()
        val beforeCm = stats[3] * 100
        val afterCm = stats[4] * 100
    }

    private val neural = NeuralMatcher(loadAsset) {
        Log.w("RgbdRefiner", "XFeat unavailable, using RootSIFT alone", it)
    }
    private var handle = create()
    private var count = 0

    /**
     * Prepares an aligned frame synchronously. Supply a 4×4 camera-to-world pose, intrinsics in
     * pixels, YUYV and Z16 byte buffers and strides in bytes. [depthScale] is raw units per metre.
     */
    fun add(
        pose: FloatArray, width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float,
        depthScale: Float, color: ByteArray, colorStride: Int, depth: ByteArray, depthStride: Int,
    ) {
        check(handle != 0L)
        require(width in 32..8192 && height in 32..8192 && width % 2 == 0)
        require(colorStride >= width * 2 && colorStride.toLong() * height <= color.size)
        require(depthStride >= width * 2 && depthStride % 2 == 0 && depthStride.toLong() * height <= depth.size)
        require(pose.size == 16 && pose.all { it.isFinite() })
        require(fx.isFinite() && fy.isFinite() && fx > 0 && fy > 0 && cx.isFinite() && cy.isFinite())
        require(depthScale.isFinite() && depthScale > 0)
        if (count == 0) neural.prepare(featuresOnly = true)
        addFrame(handle, pose, width, height, fx, fy, cx, cy, depthScale, color, colorStride, depth, depthStride)
        count++
    }

    /** JNI callback returning an empty array when only RootSIFT is available. */
    private fun features(gray: ByteArray): FloatArray = neural.descriptors(gray) ?: FloatArray(0)

    /**
     * Maps native matching and solver progress to the review UI. A callback exception aborts native
     * work.
     */
    private fun progress(stage: Int, done: Int, total: Int) {
        val ratio = done.toFloat() / total
        if (stage == 0) onProgress("Matching pairs $done/$total", .3f + .45f * ratio)
        else onProgress("Optimizing poses ${done + 1}/$total", .75f + .2f * ratio)
    }

    /**
     * Matches at least three prepared frames and solves with the first camera fixed. Enabling
     * [loops] adds nonlocal candidates. Matching consumes descriptors, so solve only once.
     */
    fun solve(loops: Boolean): Result {
        check(handle != 0L && count >= 3) { "Need at least three keyframes" }
        val stats = FloatArray(5)
        val poses = finish(handle, loops, stats)
        check(poses.size == 16 * count && poses.all { it.isFinite() }) { "Invalid RGB-D solution" }
        return Result(poses, stats)
    }

    /** Releases the native frame collection and the local feature extractor. */
    override fun close() {
        destroy(handle)
        handle = 0
        neural.close()
    }

    private external fun create(): Long
    private external fun addFrame(
        handle: Long, pose: FloatArray, width: Int, height: Int,
        fx: Float, fy: Float, cx: Float, cy: Float, depthScale: Float,
        color: ByteArray, colorStride: Int, depth: ByteArray, depthStride: Int,
    )
    private external fun finish(handle: Long, loops: Boolean, stats: FloatArray): FloatArray
    private external fun destroy(handle: Long)

    companion object {
        init { System.loadLibrary("pocket_rgbd") }
    }
}
