package pt.roundwatch.app

import android.content.Context

/** Portuguese text and colours for the pipeline's class names, labels and road names. */
fun Context.vehicleTitle(vehicle: VehicleResult): String =
    getString(R.string.vehicle_title, getString(vehicle.classText()), vehicle.id)

fun VehicleResult.classText() = when (className) {
    "car" -> R.string.class_car
    "motorcycle" -> R.string.class_motorcycle
    "bus" -> R.string.class_bus
    "truck" -> R.string.class_truck
    else -> R.string.class_unknown
}

fun VehicleResult.labelText() = when (label) {
    "COMPLIANT_EXIT_1" -> R.string.label_exit_1
    "COMPLIANT_EXIT_2PLUS" -> R.string.label_exit_2plus
    "INFRACTION_OUTER_MISUSE" -> R.string.label_outer_misuse
    "INFRACTION_DIRECT_CUTOFF" -> R.string.label_direct_cutoff
    else -> R.string.label_not_judged
}

/** The verdict, with the person's decision on the infractions already reviewed. */
fun VehicleResult.verdictText() = when (verdict) {
    Verdict.COMPLIANT -> R.string.verdict_compliant
    Verdict.INFRACTION -> when (review) {
        Review.CONFIRMED -> R.string.verdict_confirmed
        Review.REJECTED -> R.string.verdict_rejected
        null -> R.string.verdict_infraction
    }
    Verdict.NOT_JUDGED -> R.string.verdict_not_judged
}

/** A rejected infraction is grey: no longer an infraction, but not a compliant vehicle either. */
fun VehicleResult.verdictColor() =
    if (review == Review.REJECTED) R.color.not_judged else verdict.color()

fun Verdict.color() = when (this) {
    Verdict.COMPLIANT -> R.color.compliant
    Verdict.INFRACTION -> R.color.infraction
    Verdict.NOT_JUDGED -> R.color.not_judged
}

fun Context.roundaboutName(roundabout: Roundabout): String = when (roundabout.map) {
    "roundabout_2lane" -> getString(R.string.roundabout_circular)
    "roundabout_oval" -> getString(R.string.roundabout_oval)
    "town03" -> getString(R.string.roundabout_town03)
    else -> roundabout.map
}

/** "Este", or the road's own name if it has no compass name ("R30"). */
fun Context.legName(leg: String): String = when (leg) {
    "N" -> getString(R.string.north)
    "S" -> getString(R.string.south)
    "E" -> getString(R.string.east)
    "W" -> getString(R.string.west)
    else -> leg
}

/** For the map: "O" for Oeste. */
fun Context.legShort(leg: String): String = if (leg.length == 1) legName(leg).take(1) else leg

/** "1:07" for 67 seconds into the recording. */
fun clock(seconds: Float): String = "${seconds.toInt() / 60}:${"${seconds.toInt() % 60}".padStart(2, '0')}"

/** "Entrou por Este · 0:07 · Sem pisca", with the parts that are known. */
fun Context.entryText(vehicle: VehicleResult): String = listOfNotNull(
    vehicle.entryLeg?.let { getString(R.string.entered_by, legName(it)) },
    vehicle.path.firstOrNull()?.let { clock(it.time) },
    if (vehicle.blinker == Blinker.NOT_SIGNALLED) getString(R.string.no_blinker_short) else null,
).joinToString(" · ")

/** "Não sinalizou (2 mudanças de via)" for the detail screen. */
fun Context.blinkerText(vehicle: VehicleResult): String? {
    val answer = when (vehicle.blinker ?: return null) {
        Blinker.SIGNALLED -> R.string.blinker_signalled
        Blinker.NOT_SIGNALLED -> R.string.blinker_not_signalled
        Blinker.CANT_TELL -> R.string.blinker_cant_tell
    }
    val count = resources.getQuantityString(R.plurals.lane_changes, vehicle.laneChanges, vehicle.laneChanges)
    val changes = if (vehicle.laneChangeTimes.isEmpty()) count
    else getString(R.string.lane_changes_at, count, vehicle.laneChangeTimes.joinToString(", ") { clock(it) })
    return getString(R.string.blinker_value, getString(answer), changes)
}
