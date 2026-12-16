package pt.roundwatch.app

import android.content.Context
import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import pt.roundwatch.app.databinding.ActivityDetailBinding

/** One vehicle: the video of its infraction, the verdict, its path on the map and the legal citation. */
class DetailActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDetailBinding
    private var player: MediaPlayer? = null
    private var clip: Clip? = null

    /** Moves the slider and the car on the map along with the video. */
    private val follow = object : Runnable {
        override fun run() {
            if (binding.video.isPlaying) showPosition(binding.video.currentPosition)
            binding.video.postDelayed(this, 40)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDetailBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.toolbar.setNavigationOnClickListener { finish() }

        val repository = SampleResultsRepository(this)
        val roundaboutId = intent.getStringExtra(EXTRA_ROUNDABOUT)
        val roundabout = repository.roundabouts().firstOrNull { it.id == roundaboutId } ?: return finish()
        val vehicleId = intent.getIntExtra(EXTRA_VEHICLE, -1)
        val vehicle = repository.vehicles(roundabout.id).firstOrNull { it.id == vehicleId } ?: return finish()
        clip = repository.clips(roundabout.id)[vehicleId]

        showVehicle(roundabout, vehicle)
        showReview(roundabout, vehicle)
        repository.clipUri(roundabout.id, vehicleId)?.let(::showClip)
    }

    override fun onStart() {
        super.onStart()
        binding.video.post(follow)
    }

    override fun onStop() {
        binding.video.removeCallbacks(follow)
        player = null // the VideoView releases its player when the screen is hidden
        super.onStop()
    }

    private fun showVehicle(roundabout: Roundabout, vehicle: VehicleResult) = with(binding) {
        val color = ContextCompat.getColor(this@DetailActivity, vehicle.verdict.color())
        toolbar.title = vehicleTitle(vehicle)
        toolbar.subtitle = getString(R.string.roundabout_title, roundaboutName(roundabout.id))
        val judged = vehicle.verdict != Verdict.NOT_JUDGED
        description.setText(if (judged) vehicle.labelText() else R.string.details_not_judged)

        val legal = clip?.legalPath.orEmpty()
        map.detailed = true
        map.show(roundabout, vehicle.path, legal, vehicle.verdict)
        legendDriven.compoundDrawablesRelative[0]?.mutate()?.setTint(color)
        legendLegal.isVisible = legal.isNotEmpty()
        legendCameras.setText(if (clip != null) R.string.legend_cameras_video else R.string.legend_cameras)

        val unknown = getString(R.string.not_seen)
        entryValue.text = vehicle.entryLeg?.let { legName(it) } ?: unknown
        exitValue.text = vehicle.exitLeg?.let { leg ->
            vehicle.exitNumber?.let { getString(R.string.exit_value, legName(leg), it) } ?: legName(leg)
        } ?: unknown
        timeValue.text = vehicle.path.firstOrNull()?.let { clock(it.time) } ?: unknown
        citationGroup.isVisible = judged
        citation.text = vehicle.citation
    }

    /** The verdict and, for an infraction, the buttons to confirm or reject it. */
    private fun showReview(roundabout: Roundabout, vehicle: VehicleResult) = with(binding) {
        val reviews = ReviewStore(this@DetailActivity)
        val showDecision = {
            val reviewed = vehicle.copy(review = reviews[roundabout.id, vehicle.id])
            verdict.setText(reviewed.verdictText())
            verdict.setTextColor(ContextCompat.getColor(this@DetailActivity, reviewed.verdictColor()))
            reviewHint.setText(if (reviewed.isToReview) R.string.review_question else R.string.review_undo)
        }
        reviewGroup.isVisible = vehicle.verdict == Verdict.INFRACTION
        when (reviews[roundabout.id, vehicle.id]) {
            Review.CONFIRMED -> reviewButtons.check(R.id.confirm)
            Review.REJECTED -> reviewButtons.check(R.id.reject)
            null -> Unit
        }
        showDecision()
        reviewButtons.addOnButtonCheckedListener { group, _, _ ->
            reviews[roundabout.id, vehicle.id] = when (group.checkedButtonId) {
                R.id.confirm -> Review.CONFIRMED
                R.id.reject -> Review.REJECTED
                else -> null
            }
            showDecision()
        }
    }

    private fun showClip(uri: Uri) = with(binding) {
        clipGroup.isVisible = true
        video.setVideoURI(uri)
        video.setOnPreparedListener {
            player = it
            it.isLooping = true
            slider.valueTo = it.duration.coerceAtLeast(1).toFloat()
            play(true)
        }
        video.setOnErrorListener { _, _, _ ->
            clipGroup.isVisible = false
            clipError.isVisible = true
            true
        }
        playPause.setOnClickListener { play(!video.isPlaying) }
        slider.setLabelFormatter { clock(it / 1000) }
        slider.addOnChangeListener { _, value, fromUser ->
            if (fromUser) {
                play(false)
                seek(value.toInt())
                showPosition(value.toInt())
            }
        }
    }

    private fun play(playing: Boolean) = with(binding) {
        if (playing) video.start() else video.pause()
        playPause.setIconResource(if (playing) R.drawable.ic_pause else R.drawable.ic_play)
        playPause.contentDescription = getString(if (playing) R.string.pause else R.string.play)
    }

    /** VideoView.seekTo only reaches key frames, which can be seconds apart. */
    private fun seek(ms: Int) {
        val current = player
        if (current != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            current.seekTo(ms.toLong(), MediaPlayer.SEEK_CLOSEST)
        } else {
            binding.video.seekTo(ms)
        }
    }

    private fun showPosition(ms: Int) = with(binding) {
        slider.value = ms.toFloat().coerceIn(slider.valueFrom, slider.valueTo)
        clip?.let { map.time = it.start + ms / 1000f }
    }

    companion object {
        private const val EXTRA_ROUNDABOUT = "roundabout"
        private const val EXTRA_VEHICLE = "vehicle_id"

        fun intent(context: Context, roundaboutId: String, vehicleId: Int) =
            Intent(context, DetailActivity::class.java)
                .putExtra(EXTRA_ROUNDABOUT, roundaboutId)
                .putExtra(EXTRA_VEHICLE, vehicleId)
    }
}
