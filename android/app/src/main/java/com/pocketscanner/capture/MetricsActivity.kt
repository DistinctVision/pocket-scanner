package com.pocketscanner.capture

import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.VideoView
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import org.json.JSONObject
import java.io.File
import java.util.Locale

/** Browses saved run metrics, validation images and rendered videos. */
class MetricsActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = Scheme) {
                MetricsScreen(onClose = { finish() })
            }
        }
    }
}

@Composable
private fun MetricsScreen(onClose: () -> Unit) {
    val context = LocalContext.current
    var revision by remember { mutableIntStateOf(0) }
    val runs = remember(revision) { SplatRuntime.runs(context) }
    var selected by remember { mutableStateOf<File?>(null) }
    var pendingDelete by remember { mutableStateOf<File?>(null) }
    val live = SplatRuntime.ui
    BackHandler {
        if (selected != null) selected = null else onClose()
    }
    pendingDelete?.let { dir ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("Delete ${dir.name}?") },
            text = { Text("The metrics, validation pictures, and video in this run are removed.") },
            confirmButton = {
                TextButton(onClick = {
                    dir.deleteRecursively()
                    if (selected == dir) selected = null
                    pendingDelete = null
                    revision++
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text("Cancel") } },
        )
    }
    val open = selected
    if (open != null && open.isDirectory) {
        RunDetail(open, live, onBack = { selected = null })
    } else {
        RunList(runs, live, onOpen = { selected = it }, onDelete = { pendingDelete = it }, onClose = onClose)
    }
}

@Composable
private fun RunList(
    runs: List<File>,
    live: TrainUi,
    onOpen: (File) -> Unit,
    onDelete: (File) -> Unit,
    onClose: () -> Unit,
) {
    val scheme = MaterialTheme.colorScheme
    Column(
        modifier = Modifier
            .fillMaxSize()
            .belowSystemBars()
            .padding(12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Runs", color = scheme.onSurface, style = MaterialTheme.typography.titleMedium)
            TextButton(onClick = onClose) { Text("Close") }
        }
        if (live.running) {
            Text(live.status, color = scheme.onSurface)
            LinearProgressIndicator(progress = { live.fraction.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
        }
        if (runs.isEmpty()) {
            Text("No runs yet", color = scheme.onSurfaceVariant)
        }
        runs.forEach { dir ->
            Column(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Text(dir.name, color = scheme.onSurface, style = MaterialTheme.typography.titleSmall)
                Text(runLine(dir), color = scheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                if (live.running && live.runDir == dir.absolutePath) {
                    Text(live.status, color = scheme.onSurface, style = MaterialTheme.typography.bodySmall)
                }
                Row {
                    TextButton(onClick = { onOpen(dir) }) { Text("Open") }
                    TextButton(onClick = { onDelete(dir) }) { Text("Delete") }
                }
            }
        }
    }
}

/** Displays the chosen run's metric history and preview artifacts alongside its configuration. */
@Composable
private fun RunDetail(dir: File, live: TrainUi, onBack: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    var fullImage by remember { mutableStateOf<ImageBitmap?>(null) }
    var fullVideo by remember { mutableStateOf(false) }
    BackHandler(enabled = fullImage != null || fullVideo) {
        fullImage = null
        fullVideo = false
    }
    val pair = remember(dir, live.epoch, live.fraction) { SplatRuntime.readMetrics(dir) }
    val lines = buildList {
        if (pair.first.isNotEmpty()) add(series("Train", Color(0xFF8AB4F8), pair.first))
        if (pair.second.isNotEmpty()) add(series("Val", Color(0xFFF28B82), pair.second))
    }
    val pictures = remember(dir, live.epoch) {
        File(dir, "val").listFiles { file -> file.isFile && file.name.endsWith(".png") }?.sortedBy { it.name } ?: emptyList()
    }
    val video = File(dir, "video.mp4")
    val hyper = remember(dir) { hyperLines(dir) }
    Box(modifier = Modifier.fillMaxSize()) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .belowSystemBars()
            .padding(12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(dir.name, color = scheme.onSurface, style = MaterialTheme.typography.titleMedium)
            TextButton(onClick = onBack) { Text("Back") }
        }
        Text(runLine(dir), color = scheme.onSurfaceVariant)
        if (live.running && live.runDir == dir.absolutePath) {
            Text(live.status, color = scheme.onSurface)
            LinearProgressIndicator(progress = { live.fraction.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
        }
        MetricColumn(lines = lines, height = 180.dp)
        pair.second.lastOrNull()?.let { latest ->
            val mae = latest.depthMae
            val rmse = latest.depthRmse
            val coverage = latest.depthCoverage
            if (mae != null && rmse != null && coverage != null) {
                Text(
                    String.format(Locale.US, "Validation depth   MAE %.2f cm   RMSE %.2f cm   Coverage %.1f%%",
                        mae * 100, rmse * 100, coverage * 100),
                    color = scheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
        Text("Validation renders", color = scheme.onSurface, style = MaterialTheme.typography.titleSmall)
        if (pictures.isEmpty()) {
            Text("No validation pictures yet", color = scheme.onSurfaceVariant)
        } else {
            Row(modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                pictures.forEach { file ->
                    val bitmap = remember(file.absolutePath, file.lastModified()) { BitmapFactory.decodeFile(file.absolutePath) }
                    if (bitmap != null) {
                        Image(
                            bitmap = bitmap.asImageBitmap(),
                            contentDescription = file.nameWithoutExtension,
                            modifier = Modifier
                                .width(160.dp)
                                .height(120.dp)
                                .clickable { fullImage = bitmap.asImageBitmap() },
                            contentScale = ContentScale.Fit,
                        )
                    }
                }
            }
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Video", color = scheme.onSurface, style = MaterialTheme.typography.titleSmall)
            if (video.isFile && video.length() >= 32) {
                TextButton(onClick = { fullVideo = true }) { Text("Full screen") }
            }
        }
        if (!video.isFile || video.length() < 32) {
            Text(
                "No video yet. It is written after a validation pass, once the scan has at least two frames.",
                color = scheme.onSurfaceVariant,
            )
        } else if (!fullVideo) {
            AndroidView(
                modifier = Modifier.fillMaxWidth().height(220.dp),
                factory = { viewContext ->
                    VideoView(viewContext).apply {
                        setVideoURI(Uri.fromFile(video))
                        setOnPreparedListener { player ->
                            player.isLooping = true
                            start()
                        }
                    }
                },
                onRelease = { it.stopPlayback() },
            )
        }
        Text("Hyperparameters", color = scheme.onSurface, style = MaterialTheme.typography.titleSmall)
        if (hyper.isEmpty()) {
            Text("No hyperparameters recorded", color = scheme.onSurfaceVariant)
        } else {
            hyper.forEach { line ->
                Text(line, color = scheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
        fullImage?.let { bitmap -> FullscreenImage(bitmap) { fullImage = null } }
        if (fullVideo) FullscreenVideo(video) { fullVideo = false }
    }
}

/** Presents a validation image in a dismissible full-screen viewer. */
@Composable
internal fun FullscreenImage(bitmap: ImageBitmap, onClose: () -> Unit) {
    Box(modifier = Modifier.fillMaxSize().background(Color.Black).belowSystemBars().clickable(onClick = onClose)) {
        Image(
            bitmap = bitmap,
            contentDescription = "Full screen",
            modifier = Modifier.fillMaxSize().padding(8.dp),
            contentScale = ContentScale.Fit,
        )
        TextButton(onClick = onClose, modifier = Modifier.padding(12.dp)) { Text("Close") }
    }
}

/** Plays the exported run video in a dismissible full-screen viewer. */
@Composable
internal fun FullscreenVideo(file: File, onClose: () -> Unit) {
    Box(modifier = Modifier.fillMaxSize().background(Color.Black).belowSystemBars()) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { viewContext ->
                VideoView(viewContext).apply {
                    setVideoURI(Uri.fromFile(file))
                    setOnPreparedListener { player ->
                        player.isLooping = true
                        start()
                    }
                }
            },
            onRelease = { it.stopPlayback() },
        )
        TextButton(onClick = onClose, modifier = Modifier.padding(12.dp)) { Text("Close") }
    }
}

private fun series(label: String, color: Color, metrics: List<TrainMetric>): PlotLine {
    return PlotLine(
        label,
        color,
        metrics.map { it.epoch.toFloat() to it.l1 },
        metrics.map { it.epoch.toFloat() to it.ssim },
        metrics.map { it.epoch.toFloat() to it.psnr },
        metrics.map { it.epoch.toFloat() to it.gaussians.toFloat() },
    )
}

private fun runLine(dir: File): String {
    val header = runCatching { JSONObject(File(dir, "run.json").readText()) }.getOrNull()
    val planned = header?.optInt("epochs", 0) ?: 0
    val validation = header?.optBoolean("validation", false) ?: false
    val (train, held) = SplatRuntime.readMetrics(dir)
    val done = train.maxOfOrNull { it.epoch } ?: 0
    val trainPsnr = train.lastOrNull()?.let { "train %.2f".format(Locale.US, it.psnr) } ?: "train —"
    val valPsnr = if (!validation) "validation off" else held.lastOrNull()?.let { "val %.2f".format(Locale.US, it.psnr) } ?: "val —"
    val epochs = if (planned > 0) "$done / $planned epochs" else "$done epochs"
    val knobs = hyperKnobs(dir)
    val profile = if (header?.optString("profile") == "long") "Long training" else null
    val filter = header?.optJSONObject("frameSelection")?.let {
        if (it.optBoolean("enabled")) "Filter on" else "Filter off"
    }
    return listOfNotNull(profile, filter, epochs, trainPsnr, valPsnr, knobs.takeIf { it.isNotEmpty() })
        .joinToString(" · ")
}

private fun hyperLines(dir: File): List<String> {
    val json = runCatching { JSONObject(File(dir, "hyperparameters.json").readText()) }.getOrNull() ?: return emptyList()
    return json.keys().asSequence().map { key -> "$key  ${json.opt(key)}" }.toList()
}

private fun hyperKnobs(dir: File): String {
    val json = runCatching { JSONObject(File(dir, "hyperparameters.json").readText()) }.getOrNull() ?: return ""
    if (!json.has("densifyInterval") && !json.has("gradThreshold")) return ""
    val interval = json.optInt("densifyInterval", 0)
    val threshold = json.optDouble("gradThreshold", Double.NaN)
    val thresholdText = if (threshold.isFinite()) String.format(Locale.US, "%g", threshold) else "—"
    return "every $interval · grad $thresholdText"
}
