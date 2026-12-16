package pt.roundwatch.app

import kotlin.math.ceil

/** Infractions among the vehicles that entered by one road. */
data class EntryStat(val leg: String, val infractions: Int, val vehicles: Int)

/** Infractions in each interval of [stepSeconds], from the start of the recording. */
data class TimeStats(val stepSeconds: Int, val counts: List<Int>)

/** Every road of the roundabout, also those without infractions. Rejected infractions do not count. */
fun infractionsByEntry(roundabout: Roundabout, vehicles: List<VehicleResult>): List<EntryStat> =
    roundabout.legs.map { leg ->
        val entered = vehicles.filter { it.entryLeg == leg.name }
        EntryStat(leg.name, entered.count { it.countsAsInfraction }, entered.size)
    }

/**
 * Infractions over the recording, by when the vehicle was first seen (the time the list shows).
 * Long recordings are counted by the hour; shorter ones in the smallest step that gives at most 8 intervals.
 */
fun infractionsOverTime(vehicles: List<VehicleResult>): TimeStats {
    val end = vehicles.mapNotNull { it.path.lastOrNull()?.time }.maxOrNull() ?: 0f
    val step = TIME_STEPS.firstOrNull { end / it <= MAX_INTERVALS } ?: TIME_STEPS.last()
    val counts = IntArray(ceil(end / step).toInt().coerceAtLeast(1))
    vehicles.filter { it.countsAsInfraction }.mapNotNull { it.path.firstOrNull() }.forEach {
        counts[(it.time / step).toInt().coerceAtMost(counts.lastIndex)]++
    }
    return TimeStats(step, counts.toList())
}

private const val MAX_INTERVALS = 8
private val TIME_STEPS = listOf(15, 30, 60, 300, 900, 3600)
