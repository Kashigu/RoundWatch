package pt.roundwatch.app

import android.content.Context
import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import java.util.concurrent.Executors
import pt.roundwatch.app.databinding.ActivityDetailBinding

/** One vehicle: the image of its infraction, the verdict, its path on the map and the legal citation. */
class DetailActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDetailBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDetailBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.toolbar.setNavigationOnClickListener { finish() }

        val repository = ResultsRepository.get(this, intent.getBooleanExtra(EXTRA_LIVE, false))
        val roundaboutId = intent.getStringExtra(EXTRA_ROUNDABOUT)
        val roundabout = repository.roundabouts().firstOrNull { it.id == roundaboutId } ?: return finish()
        val vehicleId = intent.getIntExtra(EXTRA_VEHICLE, -1)
        val vehicle = repository.vehicles(roundabout.id).firstOrNull { it.id == vehicleId } ?: return finish()
        val infraction = repository.infractions(roundabout.id)[vehicleId]

        showVehicle(roundabout, vehicle, infraction)
        showReview(roundabout, vehicle)
        if (infraction?.hasSnapshot == true) showSnapshot(repository, roundabout, vehicleId)
    }

    private fun showVehicle(roundabout: Roundabout, vehicle: VehicleResult, infraction: Infraction?) = with(binding) {
        val color = ContextCompat.getColor(this@DetailActivity, vehicle.verdict.color())
        toolbar.title = vehicleTitle(vehicle)
        toolbar.subtitle = getString(R.string.roundabout_title, roundaboutName(roundabout))
        val judged = vehicle.verdict != Verdict.NOT_JUDGED
        description.setText(if (judged) vehicle.labelText() else R.string.details_not_judged)

        val legal = infraction?.legalPath.orEmpty()
        map.detailed = true
        map.show(roundabout, vehicle.path, legal, vehicle.verdict)
        legendDriven.compoundDrawablesRelative[0]?.mutate()?.setTint(color)
        legendLegal.isVisible = legal.isNotEmpty()
        legendCameras.setText(
            if (infraction?.hasSnapshot == true) R.string.legend_cameras_snapshot else R.string.legend_cameras,
        )

        val unknown = getString(R.string.not_seen)
        entryValue.text = vehicle.entryLeg?.let { legName(it) } ?: unknown
        exitValue.text = vehicle.exitLeg?.let { leg ->
            vehicle.exitNumber?.let { getString(R.string.exit_value, legName(leg), it) } ?: legName(leg)
        } ?: unknown
        timeValue.text = vehicle.path.firstOrNull()?.let { clock(it.time) } ?: unknown
        val blinker = blinkerText(vehicle)
        blinkerRow.isVisible = blinker != null
        blinkerValue.text = blinker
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

    /** Read off the main thread: on the live feed it comes from the PC. */
    private fun showSnapshot(repository: ResultsRepository, roundabout: Roundabout, vehicleId: Int) {
        binding.snapshotGroup.isVisible = true
        loader.execute {
            val image = repository.snapshot(roundabout.id, vehicleId)
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                binding.snapshotLoading.isVisible = false
                if (image != null) {
                    binding.snapshot.setImageBitmap(image)
                } else {
                    binding.snapshotGroup.isVisible = false
                    binding.snapshotError.isVisible = true
                }
            }
        }
    }

    companion object {
        private const val EXTRA_ROUNDABOUT = "roundabout"
        private const val EXTRA_VEHICLE = "vehicle_id"
        private const val EXTRA_LIVE = "live"
        private val loader = Executors.newSingleThreadExecutor()

        fun intent(context: Context, roundaboutId: String, vehicleId: Int, live: Boolean) =
            Intent(context, DetailActivity::class.java)
                .putExtra(EXTRA_ROUNDABOUT, roundaboutId)
                .putExtra(EXTRA_VEHICLE, vehicleId)
                .putExtra(EXTRA_LIVE, live)
    }
}
