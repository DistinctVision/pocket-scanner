package com.pocketscanner.lab

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PointF
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

enum class Model(val title: String) { WORLD("YOLO-World"), SAM("SAM3") }

data class Prediction(
    val mask: Bitmap, val count: Int, val label: String, val encoderMs: Long,
    val decoderMs: Long, val cached: Boolean, val peakMiB: Long,
) {
    val totalMs get() = encoderMs + decoderMs
}

/** All ONNX objects are confined to the activity's one background worker. */
class Segmenter(private val context: Context) : AutoCloseable {
    private val env by lazy { OrtEnvironment.getEnvironment() }
    private var embeddings: OrtSession.Result? = null
    private var decoder: OrtSession? = null
    private var cachedImage: Bitmap? = null
    private val labels by lazy { context.assets.open("labels.txt").bufferedReader().use { it.readLines() } }

    // External-data graphs require real files next to their weights. Never load these into Java arrays.
    private fun unpack(name: String): String {
        val dir = File(context.noBackupFilesDir, "v1").apply { mkdirs() }
        val file = File(dir, name.substringAfterLast('/'))
        val length = context.assets.openFd(name).use { it.length }
        if (file.length() != length) {
            val tmp = File(dir, file.name + ".tmp")
            try {
                context.assets.open(name).use { src ->
                    tmp.outputStream().use { check(src.copyTo(it, 256 * 1024) == length) }
                }
                check(tmp.renameTo(file)) { "Не удалось записать модель" }
            } finally { tmp.delete() }
        }
        return file.absolutePath
    }

    private fun session(name: String) = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        options.setCPUArenaAllocator(false)
        options.setMemoryPatternOptimization(false)
        options.addConfigEntry("session.intra_op.allow_spinning", "0")
        options.addConfigEntry("session.disable_prepacking", "1")
        env.createSession(unpack(name), options)
    }

    private fun buffer(bytes: Int) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())

    private fun input(image: Bitmap, side: Int, w: Int, h: Int, sam: Boolean): OnnxTensor {
        val scaled = Bitmap.createScaledBitmap(image, w, h, true)
        val plane = side * side
        val rgb = IntArray(plane) { 0xff727272.toInt() }
        scaled.getPixels(rgb, (side - h) / 2 * side + (side - w) / 2, side, 0, 0, w, h)
        if (scaled !== image) scaled.recycle()
        val data = buffer(plane * 12).asFloatBuffer()
        for (shift in intArrayOf(16, 8, 0)) for (c in rgb) {
            val value = (c shr shift) and 255
            data.put(if (sam) value / 127.5f - 1f else value / 255f)
        }
        data.rewind()
        return OnnxTensor.createTensor(env, data, longArrayOf(1, 3, side.toLong(), side.toLong()))
    }

    private fun OrtSession.Result.floats(key: String): FloatArray {
        val b = (get(key).get() as OnnxTensor).floatBuffer
        return FloatArray(b.remaining()).also { b.get(it) }
    }

    private fun now() = SystemClock.elapsedRealtime()

    private fun peak() = File("/proc/self/status").useLines { lines ->
        lines.firstOrNull { it.startsWith("VmHWM:") }?.substringAfter(':')?.trim()
            ?.substringBefore(' ')?.toLongOrNull()?.div(1024) ?: 0L
    }

    fun predict(model: Model, image: Bitmap, point: PointF, status: (String) -> Unit): Prediction {
        require(point.x in 0f..1f && point.y in 0f..1f)
        return if (model == Model.SAM) sam(image, point, status) else world(image, point, status)
    }

    private fun sam(image: Bitmap, point: PointF, status: (String) -> Unit): Prediction {
        val cached = cachedImage === image
        var encoderTime = 0L
        if (!cached) {
            clearImage()
            status("Подготовка SAM3")
            unpack("vision_encoder_q4.onnx_data")
            session("sam3.onnx").use { encoder ->
                input(image, 1008, 1008, 1008, true).use { tensor ->
                    status("SAM3 обрабатывает фото")
                    val start = now()
                    embeddings = encoder.run(mapOf("pixel_values" to tensor))
                    encoderTime = now() - start
                    cachedImage = image
                }
            }
        }
        status("SAM3 строит маску")
        if (decoder == null) {
            unpack("prompt_encoder_mask_decoder.onnx_data")
            decoder = session("prompt_encoder_mask_decoder.onnx")
        }
        val coords = buffer(8).asFloatBuffer().put(0, point.x * 1008).put(1, point.y * 1008)
        val label = buffer(8).asLongBuffer().put(0, 1L)
        OnnxTensor.createTensor(env, coords, longArrayOf(1, 1, 1, 2)).use { points ->
            OnnxTensor.createTensor(env, label, longArrayOf(1, 1, 1)).use { labels ->
                val empty = buffer(4).asFloatBuffer().apply { limit(0) }
                OnnxTensor.createTensor(env, empty, longArrayOf(1, 0, 4)).use { boxes ->
                    val inputs = mutableMapOf("input_points" to points, "input_labels" to labels,
                        "input_boxes" to boxes)
                    for (i in 0..2) {
                        val key = "image_embeddings.$i"
                        inputs[key] = embeddings!!.get(key).get() as OnnxTensor
                    }
                    val start = now()
                    decoder!!.run(inputs).use { result ->
                        val decoderTime = now() - start
                        val scores = result.floats("iou_scores")
                        val best = scores.indices.maxBy { scores[it] }
                        val masks = result.floats("pred_masks")
                        val present = result.floats("object_score_logits")[0] > 0
                        val logits = Grid(masks, 288, best * 288 * 288)
                        val mask = render(image) { x, y -> present && logits.at(x, y) > 0 }
                        return Prediction(mask.first, mask.second, "SAM3 Tracker", encoderTime,
                            decoderTime, cached, peak())
                    }
                }
            }
        }
    }

    private fun world(image: Bitmap, point: PointF, status: (String) -> Unit): Prediction {
        status("Подготовка YOLO-World")
        val scale = 576f / max(image.width, image.height)
        val w = max(1, (image.width * scale).roundToInt())
        val h = max(1, (image.height * scale).roundToInt())
        val dx = (576 - w) / 2
        val dy = (576 - h) / 2
        val px = point.x * w + dx
        val py = point.y * h + dy
        session("yolo/world.onnx").use { net ->
            input(image, 576, w, h, false).use { tensor ->
                status("YOLO-World ищет объекты")
                val start = now()
                net.run(mapOf("image" to tensor)).use { result ->
                    val time = now() - start
                    val rows = result.floats("predictions")
                    val proto = result.floats("prototypes")
                    // Only one object is requested. Choose the strongest mask containing the tap.
                    val candidates = (rows.indices step 38).filter { i ->
                        rows[i+4] >= 0.1f && px in rows[i]..rows[i+2] && py in rows[i+1]..rows[i+3]
                    }.sortedByDescending { rows[it+4] }
                    val channels = Array(32) { Grid(proto, 144, it * 144 * 144) }
                    val i = candidates.firstOrNull { row ->
                        var value = 0f
                        for (c in channels.indices) value += rows[row+6+c] * channels[c].at(px/576, py/576)
                        value > 0
                    }
                    val values = FloatArray(144 * 144)
                    if (i != null) for (c in 0 until 32) {
                        val coeff = rows[i+6+c]
                        for (j in values.indices) values[j] += coeff * proto[c * values.size + j]
                    }
                    val grid = Grid(values, 144)
                    val mask = render(image) { x, y ->
                        val u = x*w + dx
                        val v = y*h + dy
                        i != null && u in rows[i]..rows[i+2] && v in rows[i+1]..rows[i+3] &&
                            grid.at(u/576, v/576) > 0
                    }
                    val name = if (i == null) "Объект не найден" else
                        labels[rows[i+5].toInt()] + " · " + (rows[i+4] * 100).roundToInt() + "%"
                    return Prediction(mask.first, mask.second, name, time, 0, false, peak())
                }
            }
        }
    }

    private inline fun render(image: Bitmap, inside: (Float, Float) -> Boolean): Pair<Bitmap, Int> {
        val w = image.width
        val h = image.height
        val pixels = IntArray(w*h)
        var count = 0
        for (y in 0 until h) for (x in 0 until w) {
            if (inside((x+.5f)/w, (y+.5f)/h)) {
                count++
                pixels[y*w+x] = Color.WHITE
            } else pixels[y*w+x] = Color.BLACK
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888) to count
    }

    private class Grid(val data: FloatArray, val side: Int, val offset: Int = 0) {
        fun at(x: Float, y: Float): Float {
            val u = (x*side - .5f).coerceIn(0f, side-1f)
            val v = (y*side - .5f).coerceIn(0f, side-1f)
            val a = offset + v.toInt()*side + u.toInt()
            val b = if (u.toInt() < side-1) a+1 else a
            val dy = if (v.toInt() < side-1) side else 0
            val fx = u-u.toInt()
            val fy = v-v.toInt()
            return (data[a]*(1-fx)+data[b]*fx)*(1-fy) + (data[a+dy]*(1-fx)+data[b+dy]*fx)*fy
        }
    }

    fun clearImage() {
        embeddings?.close()
        embeddings = null
        cachedImage = null
    }

    override fun close() {
        clearImage()
        decoder?.close()
        decoder = null
    }
}
