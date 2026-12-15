package com.pocketscanner.capture

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import androidx.annotation.Keep
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Worker-confined ONNX sessions for XFeat extraction and optional LighterGlue recovery. An
 * inference failure disables this instance.
 */
internal class NeuralMatcher(
    private val loadAsset: (String) -> ByteArray,
    private val onFailure: (Throwable) -> Unit,
) : AutoCloseable {
    /** Packed XY point pairs and one 64-float descriptor per retained point. */
    private data class Features(val points: FloatArray, val descriptors: FloatArray) {
        val count get() = points.size / 2
    }

    private lateinit var environment: OrtEnvironment
    private var extractor: OrtSession? = null
    private var matcher: OrtSession? = null
    private var referenceTime = Double.NaN
    private var referenceFeatures: Features? = null
    private var disabled = false
    private val input by lazy {
        ByteBuffer.allocateDirect(WIDTH * HEIGHT * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    /**
     * Loads XFeat and, unless [featuresOnly] is set, LighterGlue. Returns false on initialization
     * failure.
     */
    fun prepare(featuresOnly: Boolean = false): Boolean = runOrDisable {
        environment = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            extractor = environment.createSession(loadAsset("slam/xfeat.onnx"), options)
            if (!featuresOnly) {
                matcher = environment.createSession(loadAsset("slam/lighterglue.onnx"), options)
            }
        }
    } != null

    /**
     * Extracts from 384×288 grayscale bytes. JNI expects all XY pairs followed by all 64-channel
     * descriptors. Returns null when inference is unavailable.
     */
    fun descriptors(pixels: ByteArray): FloatArray? = runOrDisable {
        val features = extract(checkNotNull(extractor), pixels)
        features.points + features.descriptors
    }

    /**
     * Called by Stella during recovery. Caches the reference by [timestamp] and returns groups of
     * reference x, y and current x, y in model pixels. Empty means no matches and null signals
     * failure.
     */
    @Keep
    fun match(reference: ByteArray, current: ByteArray, timestamp: Double): FloatArray? =
        runOrDisable {
            val extraction = checkNotNull(extractor)
            val first = referenceFeatures?.takeIf { referenceTime == timestamp }
                ?: extract(extraction, reference).also {
                    referenceFeatures = it
                    referenceTime = timestamp
                }
            val second = extract(extraction, current)
            if (first.count < MIN_POINTS || second.count < MIN_POINTS) EMPTY
            else match(checkNotNull(matcher), first, second)
        }

    /** Normalizes grayscale input and removes padded detections with nonpositive scores. */
    private fun extract(session: OrtSession, pixels: ByteArray): Features {
        require(pixels.size == WIDTH * HEIGHT)
        input.clear()
        for (pixel in pixels) input.put((pixel.toInt() and 0xff) / 255f)
        input.flip()
        OnnxTensor.createTensor(environment, input, longArrayOf(1, 1, HEIGHT.toLong(), WIDTH.toLong())).use { image ->
            session.run(mapOf("image" to image)).use { output ->
                // The extractor ranks all valid detections ahead of the negative padding scores.
                val scores = (output[2] as OnnxTensor).floatBuffer
                var count = 0
                while (scores.hasRemaining() && scores.get() > 0f) count++
                val points = FloatArray(count * 2)
                val descriptors = FloatArray(count * DESCRIPTOR_SIZE)
                (output[0] as OnnxTensor).floatBuffer.get(points)
                (output[1] as OnnxTensor).floatBuffer.get(descriptors)
                return Features(points, descriptors)
            }
        }
    }

    private fun tensor(values: FloatArray, channels: Int): OnnxTensor =
        OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(values),
            longArrayOf(1, (values.size / channels).toLong(), channels.toLong()),
        )

    private fun match(session: OrtSession, first: Features, second: Features): FloatArray {
        tensor(first.points, 2).use { points0 ->
            tensor(second.points, 2).use { points1 ->
                tensor(first.descriptors, DESCRIPTOR_SIZE).use { descriptors0 ->
                    tensor(second.descriptors, DESCRIPTOR_SIZE).use { descriptors1 ->
                        val inputs = mapOf(
                            "keypoints0" to points0,
                            "keypoints1" to points1,
                            "descriptors0" to descriptors0,
                            "descriptors1" to descriptors1,
                        )
                        session.run(inputs).use { output ->
                            val matches = (output[0] as OnnxTensor).longBuffer
                            check(matches.remaining() == first.count)
                            val pairs = FloatArray(first.count * 4)
                            var size = 0
                            for (index in 0 until first.count) {
                                val other = matches.get()
                                if (other < 0 || other >= second.count) continue
                                val start = index * 2
                                val end = other.toInt() * 2
                                pairs[size++] = first.points[start]
                                pairs[size++] = first.points[start + 1]
                                pairs[size++] = second.points[end]
                                pairs[size++] = second.points[end + 1]
                            }
                            return pairs.copyOf(size)
                        }
                    }
                }
            }
        }
    }

    /** Reports a runtime or linkage failure once and releases the sessions before returning null. */
    private inline fun <T> runOrDisable(block: () -> T): T? {
        if (disabled) return null
        val error = try {
            return block()
        } catch (error: Exception) {
            error
        } catch (error: LinkageError) {
            error
        }
        onFailure(error)
        close()
        return null
    }

    /** Discards cached features and closes both ONNX sessions permanently. */
    override fun close() {
        disabled = true
        referenceFeatures = null
        matcher?.close()
        matcher = null
        extractor?.close()
        extractor = null
    }

    private companion object {
        const val WIDTH = 384
        const val HEIGHT = 288
        const val DESCRIPTOR_SIZE = 64
        const val MIN_POINTS = 20
        val EMPTY = FloatArray(0)
    }
}
