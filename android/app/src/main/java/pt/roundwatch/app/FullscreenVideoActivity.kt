package pt.roundwatch.app

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.view.isVisible
import pt.roundwatch.app.databinding.ActivityFullscreenVideoBinding

/** Both cameras' live video side by side, in landscape and without the system bars. Tap a car to see its paths. */
class FullscreenVideoActivity : AppCompatActivity() {

    private lateinit var binding: ActivityFullscreenVideoBinding
    private val frames = mutableMapOf<Int, LiveFrame>()
    private val video = LiveVideo(this, { listOf(1, 2) }, ::showFrame)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityFullscreenVideoBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) // for demonstrations
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, binding.root).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
        binding.close.setOnClickListener { finish() }
        LiveVideo.selectOnTap(binding.camera1) { frames[1] }
        LiveVideo.selectOnTap(binding.camera2) { frames[2] }
    }

    override fun onStart() {
        super.onStart()
        video.start()
    }

    override fun onStop() {
        video.stop()
        super.onStop()
    }

    private fun showFrame(camera: Int, frame: LiveFrame?) = with(binding) {
        (if (camera == 1) camera1Waiting else camera2Waiting).isVisible = frame == null
        if (frame == null) return@with
        frames[camera] = frame
        (if (camera == 1) camera1 else camera2).setImageBitmap(frame.image)
        hint.text = frame.selected?.let { getString(R.string.live_video_selected, it) }
            ?: getString(R.string.live_video_hint)
    }

    companion object {
        fun intent(context: Context) = Intent(context, FullscreenVideoActivity::class.java)
    }
}
