package com.pocketscanner.lab

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.PointF
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import java.io.File

class MaskTest {
    @Test fun compare() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val image = ctx.assets.open("coffee.png").use { BitmapFactory.decodeStream(it) }
        val point = PointF(.48f, .53f)
        Segmenter(ctx).use { engine ->
            for (model in Model.entries) {
                val prediction = engine.predict(model, image, point) { Log.i("LabTest", it) }
                Log.i("LabTest", "$model $prediction")
                File(ctx.cacheDir, "$model.png").outputStream().use {
                    prediction.mask.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
                check(prediction.count in 1000..200000) { prediction.toString() }
                check(prediction.mask.width == image.width && prediction.mask.height == image.height)
                if (model == Model.SAM) {
                    val repeat = engine.predict(model, image, point) {}
                    check(repeat.cached && prediction.mask.sameAs(repeat.mask))
                    Log.i("LabTest", "Repeat $repeat")
                }
            }
        }
    }
}
