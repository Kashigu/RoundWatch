package pt.roundwatch.app

import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import com.google.android.material.chip.Chip
import pt.roundwatch.app.databinding.ActivityMainBinding
import pt.roundwatch.app.databinding.ItemRoundaboutBinding

/** Pick a roundabout, see how many vehicles broke the rule, and open any of them. */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var selected: Roundabout
    private val repository by lazy { SampleResultsRepository(this) }
    private val reviews by lazy { ReviewStore(this) }
    private val cards = mutableMapOf<String, ItemRoundaboutBinding>()
    private val adapter = VehicleAdapter {
        startActivity(DetailActivity.intent(this, selected.id, it.id))
    }
    private var vehicles: List<VehicleResult> = emptyList()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.list.adapter = adapter
        binding.stats.setOnClickListener { startActivity(StatsActivity.intent(this, selected.id)) }

        val roundabouts = repository.roundabouts()
        roundabouts.forEach(::addCard)
        val savedId = savedInstanceState?.getString(KEY_ROUNDABOUT)
        select(roundabouts.firstOrNull { it.id == savedId } ?: roundabouts.first())
        binding.filters.setOnCheckedStateChangeListener { _, _ -> showList() }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_ROUNDABOUT, selected.id)
    }

    private fun addCard(roundabout: Roundabout) {
        val card = ItemRoundaboutBinding.inflate(layoutInflater, binding.roundabouts, true)
        card.map.show(roundabout)
        card.name.text = roundaboutName(roundabout.id)
        card.root.setOnClickListener { select(roundabout) }
        cards[roundabout.id] = card
    }

    private fun select(roundabout: Roundabout) = with(binding) {
        selected = roundabout
        cards.forEach { (id, card) -> card.root.isChecked = id == roundabout.id }
        vehicles = repository.vehicles(roundabout.id)
        refresh()
        list.scrollToPosition(0)
    }

    /** Counts, filters and list, with the latest decisions. */
    private fun refresh() = with(binding) {
        vehicles = reviews.applyTo(selected.id, vehicles)
        val infractions = vehicles.count { it.countsAsInfraction }
        val toReview = vehicles.count { it.isToReview }
        val rejected = vehicles.count { it.review == Review.REJECTED }
        val compliant = vehicles.count { it.verdict == Verdict.COMPLIANT }
        val notJudged = vehicles.count { it.verdict == Verdict.NOT_JUDGED }
        summary.text = resources.getQuantityString(R.plurals.infractions_count, infractions, infractions)
        summaryTotal.text = resources.getQuantityString(R.plurals.vehicles_count, vehicles.size, vehicles.size)
        setShare(barInfraction, infractions)
        setShare(barCompliant, compliant)
        setShare(barNotJudged, notJudged + rejected)
        setCount(filterAll, R.string.filter_all, vehicles.size)
        setCount(filterInfractions, R.string.filter_infractions, infractions)
        setCount(filterToReview, R.string.filter_to_review, toReview)
        setCount(filterRejected, R.string.filter_rejected, rejected)
        setCount(filterCompliant, R.string.filter_compliant, compliant)
        setCount(filterNotJudged, R.string.filter_not_judged, notJudged)
        showList()
    }

    private fun setCount(chip: Chip, text: Int, count: Int) {
        chip.text = getString(text, count)
    }

    private fun setShare(segment: View, count: Int) {
        segment.isVisible = count > 0
        segment.layoutParams = (segment.layoutParams as LinearLayout.LayoutParams).apply { weight = count.toFloat() }
    }

    private fun showList() {
        val filter = binding.filters.checkedChipId
        val shown = vehicles.filter {
            when (filter) {
                R.id.filter_infractions -> it.countsAsInfraction
                R.id.filter_to_review -> it.isToReview
                R.id.filter_rejected -> it.review == Review.REJECTED
                R.id.filter_compliant -> it.verdict == Verdict.COMPLIANT
                R.id.filter_not_judged -> it.verdict == Verdict.NOT_JUDGED
                else -> true
            }
        }
        adapter.submit(selected, shown)
        binding.empty.isVisible = shown.isEmpty()
    }

    override fun onResume() {
        super.onResume()
        refresh() // a decision may have changed, and the chosen filter is restored by now
    }

    private companion object {
        const val KEY_ROUNDABOUT = "roundabout"
    }
}
