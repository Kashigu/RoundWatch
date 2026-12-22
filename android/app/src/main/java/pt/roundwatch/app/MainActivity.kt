package pt.roundwatch.app

import android.content.Context
import android.annotation.SuppressLint
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.widget.EditText
import android.widget.LinearLayout
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.isVisible
import com.google.android.material.chip.Chip
import com.google.android.material.snackbar.Snackbar
import java.util.concurrent.Executors
import pt.roundwatch.app.databinding.ActivityMainBinding
import pt.roundwatch.app.databinding.ItemRoundaboutBinding

/** Pick a roundabout (or follow the PC live), see how many vehicles broke the rule, and open any of them. */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val sample by lazy { SampleResultsRepository(applicationContext) }
    private val reviews by lazy { ReviewStore(this) }
    private val settings by lazy { getSharedPreferences("settings", Context.MODE_PRIVATE) }
    private val cards = mutableMapOf<String, ItemRoundaboutBinding>()
    private val adapter = VehicleAdapter { vehicle ->
        selected?.let { startActivity(DetailActivity.intent(this, it.id, vehicle.id, live)) }
    }
    private val onLiveChange = { showLive() }

    private var live = false
    private var selected: Roundabout? = null
    private var sampleChoice: Roundabout? = null
    private var vehicles: List<VehicleResult> = emptyList()

    private var video: Thread? = null
    private var camera = 1
    private var lastFrame: LiveFrame? = null

    /** Live infractions already shown, so only new ones are announced. Null until the first answer. */
    private var knownInfractions: Set<Int>? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.list.adapter = adapter
        binding.stats.setOnClickListener {
            selected?.let { startActivity(StatsActivity.intent(this, it.id, live)) }
        }
        binding.address.setOnClickListener { askAddress() }
        LiveFeed.address = settings.getString(KEY_ADDRESS, LiveFeed.DEFAULT_ADDRESS)!!

        val roundabouts = sample.roundabouts()
        roundabouts.forEach(::addCard)
        val savedId = savedInstanceState?.getString(KEY_ROUNDABOUT)
        sampleChoice = roundabouts.firstOrNull { it.id == savedId } ?: roundabouts.first()

        live = settings.getBoolean(KEY_LIVE, false)
        binding.mode.check(if (live) R.id.mode_live else R.id.mode_sample)
        binding.mode.addOnButtonCheckedListener { _, id, checked ->
            if (checked) setLive(id == R.id.mode_live)
        }
        binding.filters.setOnCheckedStateChangeListener { _, _ -> showList() }
        binding.camera.addOnButtonCheckedListener { _, id, checked ->
            if (checked) camera = if (id == R.id.camera_2) 2 else 1
        }
        listenForTaps()
        showMode()
    }

    override fun onStart() {
        super.onStart()
        if (live) {
            LiveFeed.listen(onLiveChange)
            startVideo()
        }
    }

    override fun onStop() {
        LiveFeed.stopListening(onLiveChange)
        stopVideo()
        super.onStop()
    }

    /** Fetches the chosen camera's latest picture about 10 times a second while live and on screen. */
    private fun startVideo() {
        if (video != null) return
        video = Thread {
            while (!Thread.currentThread().isInterrupted) {
                val frame = LiveFeed.frame(camera)
                runOnUiThread { showFrame(frame) }
                try {
                    Thread.sleep(if (frame == null) 1000 else 100)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { start() }
    }

    private fun stopVideo() {
        video?.interrupt()
        video = null
    }

    private fun showFrame(frame: LiveFrame?) = with(binding) {
        if (!live) return@with
        liveVideoWaiting.isVisible = frame == null
        if (frame == null) return@with
        lastFrame = frame
        liveVideo.setImageBitmap(frame.image)
        liveVideoHint.text = frame.selected?.let { getString(R.string.live_video_selected, it) }
            ?: getString(R.string.live_video_hint)
    }

    /** A tap on a car asks the PC to draw its paths; a tap on the same car, or on no car, clears them. */
    @SuppressLint("ClickableViewAccessibility") // the picture is also described; the list gives the same cars
    private fun listenForTaps() = binding.liveVideo.setOnTouchListener { view, event ->
        if (event.action == MotionEvent.ACTION_UP) {
            val frame = lastFrame
            if (frame != null && view.width > 0) {
                val scale = frame.image.width.toFloat() / view.width // the picture fills the view (both 16:9)
                val x = event.x * scale
                val y = event.y * scale
                val tapped = frame.boxes.filter { it.contains(x, y, margin = 10) }.minByOrNull { it.area }?.id
                val choice = if (tapped == frame.selected) null else tapped
                sender.execute { LiveFeed.select(choice) }
            }
        }
        true
    }

    override fun onResume() {
        super.onResume()
        refresh() // a decision may have changed, and the chosen filter is restored by now
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_ROUNDABOUT, sampleChoice?.id)
    }

    private fun setLive(on: Boolean) {
        if (on == live) return
        live = on
        settings.edit { putBoolean(KEY_LIVE, on) }
        if (on) {
            LiveFeed.listen(onLiveChange)
            startVideo()
        } else {
            LiveFeed.stopListening(onLiveChange)
            stopVideo()
        }
        showMode()
    }

    private fun showMode() = with(binding) {
        roundaboutPicker.isVisible = !live
        liveVideoGroup.isVisible = live
        address.isVisible = live
        knownInfractions = null
        if (live) {
            showLive()
        } else {
            source.setText(R.string.sample_data)
            source.setCompoundDrawablesRelativeWithIntrinsicBounds(0, 0, 0, 0)
            sampleChoice?.let(::select)
        }
    }

    private fun addCard(roundabout: Roundabout) {
        val card = ItemRoundaboutBinding.inflate(layoutInflater, binding.roundabouts, true)
        card.map.show(roundabout)
        card.name.text = roundaboutName(roundabout)
        card.root.setOnClickListener {
            sampleChoice = roundabout
            select(roundabout)
        }
        cards[roundabout.id] = card
    }

    private fun select(roundabout: Roundabout) {
        selected = roundabout
        cards.forEach { (id, card) -> card.root.isChecked = id == roundabout.id }
        vehicles = sample.vehicles(roundabout.id)
        refresh()
        binding.list.scrollToPosition(0)
    }

    /** The PC's latest answer: connection state, and the vehicles judged so far, newest first. */
    private fun showLive() {
        if (!live) return
        val session = LiveFeed.session
        val (text, dot) = when (LiveFeed.status) {
            LiveFeed.Status.CONNECTED ->
                getString(R.string.live_connected, session?.let { roundaboutName(it.roundabout) }.orEmpty()) to R.color.compliant
            LiveFeed.Status.CONNECTING -> getString(R.string.live_connecting, LiveFeed.address) to R.color.not_judged
            LiveFeed.Status.OFFLINE -> getString(R.string.live_offline, LiveFeed.address) to R.color.infraction
        }
        binding.source.text = text
        binding.source.setCompoundDrawablesRelativeWithIntrinsicBounds(R.drawable.status_dot, 0, 0, 0)
        binding.source.compoundDrawablesRelative[0]?.mutate()?.setTint(ContextCompat.getColor(this, dot))

        selected = session?.roundabout
        vehicles = session?.vehicles.orEmpty().sortedByDescending { it.id }
        announceNewInfractions()
        refresh()
    }

    private fun announceNewInfractions() {
        val now = vehicles.filter { it.verdict == Verdict.INFRACTION }
        val known = knownInfractions
        knownInfractions = now.map { it.id }.toSet()
        if (LiveFeed.session == null || known == null) return
        val newest = now.filter { it.id !in known }.maxByOrNull { it.id } ?: return
        Snackbar.make(binding.root, getString(R.string.new_infraction, vehicleTitle(newest)), Snackbar.LENGTH_LONG)
            .setAction(R.string.open) {
                selected?.let { startActivity(DetailActivity.intent(this, it.id, newest.id, true)) }
            }
            .show()
    }

    private fun askAddress() {
        val input = EditText(this).apply {
            setText(LiveFeed.address)
            hint = getString(R.string.address_hint)
            setSingleLine()
        }
        val padding = (20 * resources.displayMetrics.density).toInt()
        val frame = LinearLayout(this).apply {
            setPadding(padding, padding / 2, padding, 0)
            addView(input, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.address_title)
            .setView(frame)
            .setPositiveButton(R.string.save) { _, _ ->
                val address = input.text.toString().ifBlank { LiveFeed.DEFAULT_ADDRESS }
                settings.edit { putString(KEY_ADDRESS, address) }
                LiveFeed.address = address
                knownInfractions = null
                showLive()
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    /** Counts, filters and list, with the latest decisions. */
    private fun refresh() = with(binding) {
        selected?.let { vehicles = reviews.applyTo(it.id, vehicles) }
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
        stats.isEnabled = selected != null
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
        binding.empty.text = when {
            !live || vehicles.isNotEmpty() -> getString(R.string.empty_list)
            LiveFeed.status == LiveFeed.Status.OFFLINE -> getString(R.string.live_offline_help)
            else -> getString(R.string.live_waiting)
        }
    }

    private companion object {
        const val KEY_ROUNDABOUT = "roundabout"
        const val KEY_LIVE = "live"
        const val KEY_ADDRESS = "address"
        val sender = Executors.newSingleThreadExecutor()
    }
}
