package com.pocketscanner.lab

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import java.io.File

class ScreenTest {
    private fun View.buttons(): List<Button> = when (this) {
        is Button -> listOf(this)
        is ViewGroup -> (0 until childCount).flatMap { getChildAt(it).buttons() }
        else -> emptyList()
    }

    @Test fun demo() {
        val test = InstrumentationRegistry.getInstrumentation()
        val context = test.targetContext
        val activity = test.startActivitySync(Intent(context, LabActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        val root = activity.window.decorView
        fun snapshot(name: String) {
            val image = Bitmap.createBitmap(root.width,root.height,Bitmap.Config.ARGB_8888)
            root.draw(Canvas(image))
            File(context.cacheDir, "$name.png").outputStream().use {
                image.compress(Bitmap.CompressFormat.PNG,100,it)
            }
        }
        try {
            test.waitForIdleSync()
            test.runOnMainSync {
                snapshot("start")
                root.buttons().single { it.text == "Сравнить маски" }.performClick()
            }
            for (i in 0 until 1200) {
                Thread.sleep(200)
                var complete = false
                test.runOnMainSync {
                    complete = root.buttons().single { it.text == "Сохранить PNG" }.isEnabled
                    if (complete) {
                        snapshot("result")
                        val buttons = root.buttons()
                        check(buttons.single { it.text.startsWith("SAM3") }.text.contains("мс"))
                        val world = buttons.single { it.text.startsWith("YOLO-World") }
                        check(world.text.contains("мс"))
                        world.performClick()
                        snapshot("world")
                        buttons.single { it.text == "Только маска" }.performClick()
                        snapshot("binary")
                    }
                }
                if (complete) return
            }
            error("YOLO-World did not return a mask")
        } finally {
            test.runOnMainSync { activity.finish() }
        }
    }
}
