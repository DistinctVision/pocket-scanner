package com.pocketscanner.lab

import android.app.Activity
import android.app.AlertDialog
import android.content.*
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.os.*
import android.view.*
import android.widget.*
import java.util.concurrent.Executors
import kotlin.math.*

private val mint = 0xff99efd1.toInt()
private val panel = 0xff202c34.toInt()
private val ink = 0xff0f181f.toInt()
private val muted = 0xffabbfc7.toInt()
private fun Context.dp(n: Int) = (resources.displayMetrics.density * n).roundToInt()
private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
    setColor(color)
    cornerRadius = radius.toFloat()
}

/** Points are fractions of the actual image, excluding letterboxing. */
private class PhotoView(context: Context, val select: (PointF) -> Unit) : View(context) {
    lateinit var photo: Bitmap
    var point = PointF(.48f, .53f)
    var mask: Bitmap? = null
    var mode = 0
    private val bounds = RectF()
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val overlay = ColorMatrixColorFilter(floatArrayOf(
        0f,0f,0f,0f,72f, 0f,0f,0f,0f,248f, 0f,0f,0f,0f,191f, .53f,0f,0f,0f,0f,
    ))
    init {
        background = rounded(0xff070e13.toInt(), context.dp(18))
        clipToOutline = true
        contentDescription = "Коснитесь объекта на фотографии"
    }

    override fun onDraw(canvas: Canvas) {
        val scale = min(width.toFloat()/photo.width, height.toFloat()/photo.height)
        val dx = (width - photo.width*scale)/2
        val dy = (height - photo.height*scale)/2
        bounds.set(dx, dy, width-dx, height-dy)
        paint.color = Color.WHITE
        val radius = context.dp(14).toFloat()
        canvas.clipPath(Path().apply { addRoundRect(bounds,radius,radius,Path.Direction.CW) })
        canvas.drawBitmap(photo, null, bounds, paint)
        mask?.let {
            if (mode == 0) paint.colorFilter = overlay
            if (mode != 2) canvas.drawBitmap(it, null, bounds, paint)
            paint.colorFilter = null
        }
        if (mode != 1 || mask == null) {
            val x = dx + bounds.width()*point.x
            val y = dy + bounds.height()*point.y
            paint.color = ink
            canvas.drawCircle(x,y,context.dp(9).toFloat(),paint)
            paint.color = Color.WHITE
            canvas.drawCircle(x,y,context.dp(7).toFloat(),paint)
            paint.color = 0xff058460.toInt()
            canvas.drawCircle(x,y,context.dp(4).toFloat(),paint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled || !bounds.contains(event.x,event.y)) return false
        if (event.actionMasked == MotionEvent.ACTION_UP) {
            point = PointF((event.x-bounds.left)/bounds.width(), (event.y-bounds.top)/bounds.height())
            select(point)
            performClick()
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}

class LabActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val engine by lazy { Segmenter(applicationContext) }
    private lateinit var screen: LinearLayout
    private lateinit var photo: PhotoView
    private lateinit var status: TextView
    private lateinit var details: TextView
    private lateinit var progress: ProgressBar
    private lateinit var start: Button
    private lateinit var save: Button
    private lateinit var share: Button
    private lateinit var picker: Button
    private lateinit var example: Button
    private lateinit var display: Button
    private val modelButtons = mutableMapOf<Model, Button>()
    private val results = mutableMapOf<Model, Prediction>()
    private var active = Model.WORLD
    private var busy = false
    private var saveMask: Bitmap? = null
    private var stage = ""
    private var started = 0L
    private val tick = object : Runnable {
        override fun run() {
            if (busy && !isDestroyed) {
                status.text = "$stage  ·  ${(SystemClock.elapsedRealtime()-started)/1000} с"
                status.postDelayed(this, 500)
            }
        }
    }

    private fun text(value: String, size: Int, color: Int = Color.WHITE) = TextView(this).apply {
        text = value
        textSize = size.toFloat()
        setTextColor(color)
        setLineSpacing(dp(2).toFloat(), 1f)
    }

    private fun button(label: String, action: () -> Unit) = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 14f
        minWidth = 0
        minHeight = dp(48)
        setPadding(dp(6),dp(6),dp(6),dp(6))
        stateListAnimator = null
        setOnClickListener { action() }
        style(false)
    }

    private fun Button.style(primary: Boolean) {
        background = rounded(if (primary) mint else panel, dp(13))
        setTextColor(if (primary) ink else Color.WHITE)
    }

    private fun add(view: View, top: Int, height: Int = -2) {
        screen.addView(view, LinearLayout.LayoutParams(-1, height).apply { topMargin = dp(top) })
    }

    private fun row(vararg buttons: Button) {
        val line = LinearLayout(this)
        buttons.forEachIndexed { index, b ->
            line.addView(b, LinearLayout.LayoutParams(0,-1,1f).apply {
                if (index > 0) marginStart = dp(8)
            })
        }
        add(line, 10)
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val scroll = ScrollView(this).apply {
            setBackgroundColor(ink)
            isFillViewport = true
            setOnApplyWindowInsetsListener { v, insets ->
                @Suppress("DEPRECATION")
                v.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop,
                    insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
                insets
            }
        }
        screen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18),dp(16),dp(18),dp(24))
        }
        scroll.addView(screen)
        setContentView(scroll)
        val header = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        header.addView(text("Mask Lab", 27).apply { typeface = Typeface.DEFAULT_BOLD },
            LinearLayout.LayoutParams(0,-2,1f))
        header.addView(text("CPU   /   ARM64", 12, mint).apply { letterSpacing = .06f })
        add(header,0)
        picker = button("Выбрать фото") {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                type = "image/*"
                addCategory(Intent.CATEGORY_OPENABLE)
            }, 1)
        }
        example = button("Пример") { demo() }
        row(picker,example)
        photo = PhotoView(this) {
            reset("Точка выбрана. Запустите сравнение или одну модель.")
        }
        add(photo,12,dp(244))
        for (m in Model.entries) {
            modelButtons[m] = button(m.title) {
                active = m
                if (results.containsKey(m)) refresh() else runModels(listOf(m))
            }
        }
        row(modelButtons.getValue(Model.WORLD), modelButtons.getValue(Model.SAM))
        start = button("Сравнить маски") { runModels(Model.entries) }.apply { style(true) }
        add(start,10)
        progress = ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal).apply {
            isIndeterminate = true
            indeterminateTintList = android.content.res.ColorStateList.valueOf(mint)
        }
        add(progress,4,dp(5))
        status = text("",14,mint)
        add(status,6)
        details = text("",14,muted)
        add(details,5)
        display = button("Только маска") { photo.mode = (photo.mode+1)%3; refresh() }
        save = button("Сохранить PNG") {
            saveMask = results[active]?.mask
            startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                type = "image/png"
                addCategory(Intent.CATEGORY_OPENABLE)
                putExtra(Intent.EXTRA_TITLE, "mask-${active.name.lowercase()}-${System.currentTimeMillis()}.png")
            }, 2)
        }
        row(display, save)
        share = button("Поделиться замерами") {
            startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_TEXT, report())
            }, "Замеры без фото"))
        }
        add(share,10)
        add(text("SAM3 выделяет объект по точке. YOLO-World-Seg ищет объект из 152 классов под точкой. Обработка выполняется на телефоне.", 13, muted),16)
        add(button("О моделях и лицензиях") { licenses() },10)
        demo()
    }

    private fun demo() {
        val bitmap = assets.open("coffee.png").use { BitmapFactory.decodeStream(it) }
        setPhoto(bitmap, PointF(.48f,.53f))
    }

    private fun setPhoto(bitmap: Bitmap, point: PointF) {
        worker.execute { engine.clearImage() }
        photo.photo = bitmap
        photo.point = point
        reset("Коснитесь объекта на фото. Можно сразу сравнить маски по отмеченной точке.")
    }

    private fun reset(message: String) {
        results.clear()
        photo.mode = 0
        status.text = message
        refresh()
    }

    private fun refresh() {
        val prediction = results[active]
        modelButtons.forEach { (m, b) ->
            b.style(m == active && prediction != null)
            b.text = m.title + (results[m]?.let { if (it.cached) "\n${it.totalMs} мс · кеш" else "\n${it.totalMs} мс" } ?: "")
        }
        photo.isEnabled = !busy
        photo.mask = prediction?.mask
        photo.invalidate()
        progress.visibility = if (busy) View.VISIBLE else View.INVISIBLE
        for (control in listOf(start,picker,example) + modelButtons.values) {
            control.isEnabled = !busy
            control.alpha = if (busy) .55f else 1f
        }
        start.text = when {
            busy -> "Обработка…"
            results.size == 2 -> "Повторить сравнение"
            else -> "Сравнить маски"
        }
        details.text = if (prediction == null) {
            "Первый запуск SAM3 может занять больше минуты. Оставьте приложение открытым."
        } else describe(active, prediction)
        display.text = listOf("Только маска","Исходное фото","Наложение")[photo.mode]
        display.isEnabled = !busy && prediction != null
        save.isEnabled = !busy && (prediction?.count ?: 0) > 0
        share.isEnabled = !busy && results.isNotEmpty()
        for (control in listOf(display, save, share)) control.alpha = if (control.isEnabled) 1f else .4f
    }

    private fun describe(model: Model, p: Prediction): String {
        val time = if (model == Model.WORLD) "Сеть ${p.totalMs} мс" else
            (if (p.cached) "Кадр из кеша" else "Энкодер ${p.encoderMs} мс") + " · Декодер ${p.decoderMs} мс"
        val area = 100f * p.count / photo.photo.width / photo.photo.height
        return "%s · Маска %.1f%%\n%s\nПик памяти приложения %d МиБ".format(p.label,area,time,p.peakMiB)
    }

    private fun report() = buildString {
        appendLine("Mask Lab 0.1 · ${Build.MANUFACTURER} ${Build.MODEL} · Android ${Build.VERSION.RELEASE}")
        appendLine("ONNX Runtime 1.23.2 · CPU ×2 · ${photo.photo.width}×${photo.photo.height}")
        appendLine("Точка %.3f, %.3f".format(photo.point.x,photo.point.y))
        for ((m,p) in results) appendLine("${m.title} · ${describe(m,p)}")
        append("Время сети без загрузки и обработки результата. RSS с начала процесса.")
    }

    private fun loading(message: String) {
        busy = true
        started = SystemClock.elapsedRealtime()
        stage = message
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        tick.run()
        refresh()
    }

    private fun done(message: String) {
        busy = false
        status.removeCallbacks(tick)
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        status.text = message
        refresh()
    }

    private fun runModels(models: List<Model>) {
        if (busy) return
        val image = photo.photo
        val point = photo.point
        photo.mode = 0
        models.forEach { results.remove(it) }
        loading("Запуск")
        worker.execute {
            val errors = mutableListOf<String>()
            // A comparison always measures both full models, even after a previous tap.
            if (models.size > 1) engine.clearImage()
            for (model in models) {
                if (isDestroyed || isFinishing) break
                try {
                    val pred = engine.predict(model,image,point) { msg -> runOnUiThread { stage = msg } }
                    runOnUiThread {
                        if (!isDestroyed) {
                            results[model] = pred
                            active = model
                            refresh()
                        }
                    }
                } catch (e: Exception) {
                    errors += "${model.title} · ${e.message?.take(160)}"
                }
            }
            runOnUiThread {
                if (!isDestroyed) done(when {
                    errors.isNotEmpty() -> errors.joinToString("\n")
                    results.size == 2 -> "Переключайте модели, чтобы сравнить маски."
                    else -> "Готово. Для сравнения нажмите на вторую модель."
                })
            }
        }
    }

    @Deprecated("Platform document chooser")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode,resultCode,data)
        val mask = saveMask
        saveMask = null
        val uri = data?.data ?: return
        if (resultCode != RESULT_OK || busy) return
        loading(if (requestCode == 1) "Загрузка фото" else "Сохранение")
        worker.execute {
            try {
                if (requestCode == 1) {
                    val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver,uri)) { d, info, _ ->
                        val w = info.size.width
                        val h = info.size.height
                        val ratio = min(1f, 1600f/max(w,h))
                        d.setTargetSize(max(1,(w*ratio).roundToInt()),max(1,(h*ratio).roundToInt()))
                        d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                        d.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                    }
                    runOnUiThread {
                        if (isDestroyed || isFinishing) return@runOnUiThread
                        done("")
                        setPhoto(bitmap,PointF(.5f,.5f))
                    }
                } else {
                    checkNotNull(contentResolver.openOutputStream(uri)).use {
                        check(mask?.compress(Bitmap.CompressFormat.PNG,100,it) == true)
                    }
                    runOnUiThread { done("Маска сохранена в PNG") }
                }
            } catch (e: Exception) {
                runOnUiThread { done("Ошибка файла · ${e.message?.take(140)}") }
            }
        }
    }

    private fun licenses() {
        val names = arrayOf("SAM3 Tracker","YOLO-World-Seg M","ONNX Runtime","152 класса YOLO")
        val files = listOf("SAM-LICENSE.txt","YOLO-LICENSE.txt","ORT-LICENSE.txt","labels.txt")
        AlertDialog.Builder(this).setTitle("Модели и лицензии").setItems(names) { _, i ->
            val info = assets.open(files[i]).bufferedReader().use { it.readText() }
            val sources = listOf(
                "Meta SAM3 · onnx-community/sam3-tracker-ONNX · Q4, 1008 × 1008",
                "AILab-CVC/YOLO-World · LVIS M · 576 × 576\nhttps://huggingface.co/wondervictor/YOLO-World\nЭкспорт в assets/source/export_world.py",
                "Microsoft ONNX Runtime 1.23.2",
                "Английские названия классов",
            )
            AlertDialog.Builder(this).setTitle(names[i]).setMessage(sources[i]+"\n\n"+info)
                .setPositiveButton("Закрыть",null).show()
        }.setPositiveButton("Закрыть", null).show()
    }

    override fun onDestroy() {
        status.removeCallbacks(tick)
        worker.execute { engine.close() }
        worker.shutdown()
        super.onDestroy()
    }
}
