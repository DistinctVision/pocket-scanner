package com.pocketscanner.capture

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/**
 * Main-thread owner of the capture session shared across activities. Each successful [retain] needs
 * a matching [release].
 */
internal object CaptureRuntime {
    var ui by mutableStateOf(CaptureUi())
    var session: RealSenseSession? = null
        private set
    private var refs = 0

    /** Starts the camera for the first owner and returns the shared session to subsequent owners. */
    fun retain(context: Context): RealSenseSession {
        refs++
        val existing = session
        if (existing != null) return existing
        val created = RealSenseSession(context.applicationContext) { ui = it }
        session = created
        created.start()
        return created
    }

    /** Stops capture and the Vulkan engine when the final activity releases its reference. */
    fun release() {
        refs = (refs - 1).coerceAtLeast(0)
        if (refs > 0) return
        session?.stop()
        session = null
    }
}

/** Opens review over the current scan. */
internal fun Activity.openRefine() {
    startMotion(Intent(this, RefineActivity::class.java), R.anim.enter_from_right, R.anim.exit_to_left)
}

/** Presents settings over the current capture activity. */
internal fun Activity.openSettings() {
    startMotion(Intent(this, SettingsActivity::class.java), R.anim.enter_from_bottom, R.anim.fade_hold)
}

/** Opens the scan library, preserving whether the caller is already reviewing a scan. */
internal fun Activity.openScans(fromRefine: Boolean) {
    val intent = Intent(this, ScansActivity::class.java)
        .putExtra(ScansActivity.EXTRA_FROM_REFINE, fromRefine)
    startMotion(intent, R.anim.enter_from_bottom, R.anim.fade_hold)
}

/** Closes the current activity with the reverse review transition. */
internal fun Activity.finishBack() {
    finishMotion(R.anim.enter_from_left, R.anim.exit_to_right)
}

/** Dismisses the settings sheet with its closing animation. */
internal fun Activity.finishSettings() {
    finishMotion(R.anim.fade_hold, R.anim.exit_to_bottom)
}

/** Dismisses the scan library with its closing animation. */
internal fun Activity.finishScans() {
    finishMotion(R.anim.fade_hold, R.anim.exit_to_bottom)
}

private fun Activity.startMotion(intent: Intent, enter: Int, exit: Int) {
    if (Build.VERSION.SDK_INT >= 34) {
        overrideActivityTransition(Activity.OVERRIDE_TRANSITION_OPEN, enter, exit)
    }
    startActivity(intent)
    if (Build.VERSION.SDK_INT < 34) {
        @Suppress("DEPRECATION")
        overridePendingTransition(enter, exit)
    }
}

private fun Activity.finishMotion(enter: Int, exit: Int) {
    if (Build.VERSION.SDK_INT >= 34) {
        overrideActivityTransition(Activity.OVERRIDE_TRANSITION_CLOSE, enter, exit)
    }
    finish()
    if (Build.VERSION.SDK_INT < 34) {
        @Suppress("DEPRECATION")
        overridePendingTransition(enter, exit)
    }
}
