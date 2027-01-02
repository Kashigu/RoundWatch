package pt.roundwatch.app

import org.json.JSONArray
import org.json.JSONObject

enum class Verdict { COMPLIANT, INFRACTION, NOT_JUDGED }

/** What the blinker check (roundwatch/blinkers/checker.py) saw before a car's lane changes and its exit. */
enum class Blinker(val key: String) {
    SIGNALLED("signalled"), NOT_SIGNALLED("not signalled"), CANT_TELL("can't tell");

    companion object {
        fun from(key: String?) = entries.firstOrNull { it.key == key }
    }
}

/** A lane change or, if [leftRing], the exit from the ring: both have to be signalled. */
data class BlinkerMove(val time: Float, val leftRing: Boolean, val blinker: Blinker)

/** Position on the road in metres (CARLA frame: x to the right, y down on the map). */
data class Point(val x: Float, val y: Float)

/** Where the vehicle was, [time] seconds into the recording. */
data class TrackPoint(val position: Point, val time: Float)

/** One vehicle: its verdict (compliance_results.json), its class and its path (tracks.json). */
data class VehicleResult(
    val id: Int,
    val className: String,
    val label: String,
    val isCompliant: Boolean,
    val citation: String,
    val entryLeg: String?,
    val exitLeg: String?,
    val exitNumber: Int?,
    val path: List<TrackPoint>,
    val review: Review? = null,
    /** One answer for all the [blinkerMoves]; null when there are none or blinkers were not checked. */
    val blinker: Blinker? = null,
    val blinkerMoves: List<BlinkerMove> = emptyList(),
) {
    /** The pipeline also sets is_compliant on cars it could not judge, so the label decides. */
    val verdict: Verdict
        get() = when {
            label.startsWith("INFRACTION") -> Verdict.INFRACTION
            label.startsWith("COMPLIANT") && isCompliant -> Verdict.COMPLIANT
            else -> Verdict.NOT_JUDGED
        }

    /** An infraction the system found and nobody rejected. */
    val countsAsInfraction: Boolean
        get() = verdict == Verdict.INFRACTION && review != Review.REJECTED

    val isToReview: Boolean
        get() = verdict == Verdict.INFRACTION && review == null
}

/** Reads the two JSON files that roundwatch/pipeline.py writes to work/output/. */
object ResultsParser {
    fun parse(complianceJson: String, tracksJson: String) = parse(JSONObject(complianceJson), JSONObject(tracksJson))

    fun parse(compliance: JSONObject, tracks: JSONObject): List<VehicleResult> {
        return compliance.keys().asSequence().map { id ->
            val result = compliance.getJSONObject(id)
            val features = result.optJSONObject("features") ?: JSONObject()
            val track = tracks.optJSONObject(id) ?: JSONObject()
            val blinker = result.optJSONObject("blinker")
            VehicleResult(
                id = id.toInt(),
                className = track.optString("class_name"),
                label = result.getString("label"),
                isCompliant = result.getBoolean("is_compliant"),
                citation = result.getString("citation"),
                entryLeg = features.text("entry_leg"),
                exitLeg = features.text("exit_leg"),
                exitNumber = if (features.isNull("exit_number")) null else features.getInt("exit_number"),
                path = track.optJSONArray("trajectory_road").items().map {
                    TrackPoint(it.point(), it.getDouble(2).toFloat())
                },
                blinker = Blinker.from(blinker?.optString("result")),
                blinkerMoves = blinker?.optJSONArray("moves").objects().mapNotNull { move ->
                    Blinker.from(move.getString("blinker"))?.let {
                        BlinkerMove(move.getDouble("time_s").toFloat(), move.getString("kind") == "ring exit", it)
                    }
                },
            )
        }.sortedBy { it.id }.toList()
    }

    private fun JSONObject.text(key: String) = if (isNull(key)) null else getString(key)
}

/** The elements of an array of arrays; empty if the array is missing. */
fun JSONArray?.items(): List<JSONArray> =
    if (this == null) emptyList() else List(length()) { getJSONArray(it) }

/** The objects of an array of objects; empty if the array is missing. */
fun JSONArray?.objects(): List<JSONObject> =
    if (this == null) emptyList() else List(length()) { getJSONObject(it) }

fun JSONArray.point() = Point(getDouble(0).toFloat(), getDouble(1).toFloat())
