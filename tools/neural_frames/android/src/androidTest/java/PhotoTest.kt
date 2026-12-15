package com.pocketscanner.lab

import android.app.Activity
import android.app.Instrumentation
import android.content.Intent
import android.content.IntentFilter
import android.graphics.BitmapFactory
import android.net.Uri
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.TextView
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import java.io.File

class PhotoTest {
    private fun View.texts(): List<TextView> = when (this) {
        is TextView -> listOf(this)
        is ViewGroup -> (0 until childCount).flatMap { getChildAt(it).texts() }
        else -> emptyList()
    }

    /** Exercise the document callbacks with app-private files, without launching a system picker. */
    @Test fun importAndSave() {
        val test = InstrumentationRegistry.getInstrumentation()
        val context = test.targetContext
        val input = File(context.cacheDir,"photo.png")
        val output = File(context.cacheDir,"exported.png")
        context.assets.open("coffee.png").use { src -> input.outputStream().use { src.copyTo(it) } }
        fun intercept(action: String, file: File) = test.addMonitor(
            IntentFilter(action).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                addDataType("image/*")
            }, Instrumentation.ActivityResult(Activity.RESULT_OK,Intent().setData(Uri.fromFile(file))), true)
        val open = intercept(Intent.ACTION_OPEN_DOCUMENT,input)
        val save = intercept(Intent.ACTION_CREATE_DOCUMENT,output)
        val activity = test.startActivitySync(Intent(context,LabActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        val root = activity.window.decorView
        fun click(label: String) = test.runOnMainSync {
            val b = root.texts().filterIsInstance<Button>().single { it.text == label }
            check(b.isEnabled)
            b.performClick()
        }
        fun awaitResult(matches: (TextView) -> Boolean) {
            repeat(150) {
                Thread.sleep(100)
                var done = false
                test.runOnMainSync { done = root.texts().any(matches) }
                if (done) return
            }
            test.runOnMainSync { error(root.texts().map { it.text }.toString()) }
        }
        try {
            click("Выбрать фото")
            check(open.hits == 1)
            awaitResult { it.text == "YOLO-World" && it.isEnabled }
            click("YOLO-World")
            awaitResult { it.text == "Сохранить PNG" && it.isEnabled }
            click("Сохранить PNG")
            check(save.hits == 1)
            awaitResult { it.text == "Маска сохранена в PNG" }
            val bitmap = BitmapFactory.decodeFile(output.path)
            check(bitmap.width == 600 && bitmap.height == 400)
            check(bitmap.getPixel(300,200) != bitmap.getPixel(0,0))
        } finally {
            test.removeMonitor(open)
            test.removeMonitor(save)
            test.runOnMainSync { activity.finish() }
            input.delete()
            output.delete()
        }
    }
}
