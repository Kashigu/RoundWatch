package pt.roundwatch.app

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import pt.roundwatch.app.databinding.ActivityStatsBinding
import pt.roundwatch.app.databinding.ItemEntryStatBinding

/** Infractions of one roundabout by entry road and over time. */
class StatsActivity : AppCompatActivity() {

    private lateinit var binding: ActivityStatsBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityStatsBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.toolbar.setNavigationOnClickListener { finish() }

        val repository = ResultsRepository.get(this, intent.getBooleanExtra(EXTRA_LIVE, false))
        val id = intent.getStringExtra(EXTRA_ROUNDABOUT)
        val roundabout = repository.roundabouts().firstOrNull { it.id == id } ?: return finish()
        val vehicles = ReviewStore(this).applyTo(roundabout.id, repository.vehicles(roundabout.id))
        binding.toolbar.subtitle = getString(R.string.roundabout_title, roundaboutName(roundabout))
        showTotals(vehicles)
        showEntries(infractionsByEntry(roundabout, vehicles))
        showTime(infractionsOverTime(vehicles))
        showBlinkers(vehicles)
    }

    /** Hidden when no vehicle was checked, as in the samples. */
    private fun showBlinkers(vehicles: List<VehicleResult>) = with(binding) {
        val answers = vehicles.mapNotNull { it.blinker }.groupingBy { it }.eachCount()
        blinkerGroup.isVisible = answers.isNotEmpty()
        blinkerTotals.text = getString(
            R.string.blinker_totals,
            answers[Blinker.SIGNALLED] ?: 0,
            answers[Blinker.NOT_SIGNALLED] ?: 0,
            answers[Blinker.CANT_TELL] ?: 0,
        )
    }

    private fun showTotals(vehicles: List<VehicleResult>) = with(binding) {
        val found = vehicles.filter { it.verdict == Verdict.INFRACTION }
        val counted = found.count { it.countsAsInfraction }
        summary.text = resources.getQuantityString(R.plurals.infractions_count, counted, counted)
        summaryTotal.text = resources.getQuantityString(R.plurals.vehicles_count, vehicles.size, vehicles.size)
        reviews.text = getString(
            R.string.review_totals,
            found.count { it.review == Review.CONFIRMED },
            found.count { it.review == null },
            found.count { it.review == Review.REJECTED },
        )
    }

    private fun showEntries(entries: List<EntryStat>) {
        val highest = entries.maxOf { it.infractions }.coerceAtLeast(1)
        entries.forEach { entry ->
            val row = ItemEntryStatBinding.inflate(layoutInflater, binding.entries, true)
            row.name.text = legName(entry.leg)
            row.value.text = if (entry.vehicles == 0) {
                getString(R.string.no_vehicles)
            } else {
                resources.getQuantityString(R.plurals.entry_value, entry.vehicles, entry.infractions, entry.vehicles)
            }
            setWeight(row.bar, entry.infractions)
            setWeight(row.rest, highest - entry.infractions)
        }
    }

    private fun setWeight(view: View, value: Int) {
        view.layoutParams = (view.layoutParams as LinearLayout.LayoutParams).apply { weight = value.toFloat() }
    }

    private fun showTime(stats: TimeStats) = with(binding) {
        val labels = stats.counts.indices.map { axisTime(it * stats.stepSeconds, stats.stepSeconds) }
        timeCaption.text = getString(R.string.time_caption, stepText(stats.stepSeconds))
        timeChart.show(stats.counts, labels)
        timeChart.contentDescription = labels.zip(stats.counts).joinToString { (time, count) -> "$time: $count" }
    }

    private fun axisTime(seconds: Int, step: Int) =
        if (step >= 3600) "${seconds / 3600} h" else clock(seconds.toFloat())

    private fun stepText(step: Int) = when {
        step >= 3600 -> getString(R.string.step_hour)
        step >= 60 -> resources.getQuantityString(R.plurals.step_minutes, step / 60, step / 60)
        else -> getString(R.string.step_seconds, step)
    }

    companion object {
        private const val EXTRA_ROUNDABOUT = "roundabout"
        private const val EXTRA_LIVE = "live"

        fun intent(context: Context, roundaboutId: String, live: Boolean) =
            Intent(context, StatsActivity::class.java)
                .putExtra(EXTRA_ROUNDABOUT, roundaboutId)
                .putExtra(EXTRA_LIVE, live)
    }
}
