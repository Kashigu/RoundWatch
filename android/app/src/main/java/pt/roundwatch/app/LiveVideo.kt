package pt.roundwatch.app

import android.annotation.SuppressLint
import android.app.Activity
import android.view.MotionEvent
import android.view.View
import java.util.concurrent.Executors

/**
 * Fetches the latest picture of each camera in [cameras] about 10 times a second, between [start] and [stop],
 * and hands it to [onFrame] on the main thread (null while the PC sends no video).
 */
class LiveVideo(
    private val activity: Activity,
    private val cameras: () -> List<Int>,
    private val onFrame: (camera: Int, frame: LiveFrame?) -> Unit,
) {
    private var thread: Thread? = null

    fun start() {
        if (thread != null) return
        thread = Thread {
            while (!Thread.currentThread().isInterrupted) {
                val frames = cameras().map { it to LiveFeed.frame(it) }
                activity.runOnUiThread { frames.forEach { (camera, frame) -> onFrame(camera, frame) } }
                try {
                    Thread.sleep(if (frames.any { it.second == null }) 1000 else 100)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { start() }
    }

    fun stop() {
        thread?.interrupt()
        thread = null
    }

    companion object {
        private val sender = Executors.newSingleThreadExecutor()

        /**
         * A tap on a car in [view] asks the PC to draw its paths; a tap on the same car, or on no car, clears them.
         * [view] must show [frame]'s picture filling it exactly (both 16:9).
         */
        @SuppressLint("ClickableViewAccessibility") // the picture is described; the list gives the same cars
        fun selectOnTap(view: View, frame: () -> LiveFrame?) = view.setOnTouchListener { _, event ->
            val shown = frame()
            if (event.action == MotionEvent.ACTION_UP && shown != null && view.width > 0) {
                val scale = shown.image.width.toFloat() / view.width
                val x = event.x * scale
                val y = event.y * scale
                val tapped = shown.boxes.filter { it.contains(x, y, margin = 10) }.minByOrNull { it.area }?.id
                val choice = if (tapped == shown.selected) null else tapped
                sender.execute { LiveFeed.select(choice) }
            }
            true
        }
    }
}
