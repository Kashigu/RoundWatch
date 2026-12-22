package pt.roundwatch.app

import org.json.JSONObject

/** A road at the roundabout and the direction it lies in, seen from the centre. */
data class Leg(val name: String, val angleDeg: Float)

/** Shape of a roundabout, for the top-down map. [map] names the roundabout; [id] also tells live sessions apart. */
data class Roundabout(
    val id: String,
    val map: String,
    val centre: Point,
    val legs: List<Leg>,
    val cameras: List<Point>,
    val lanes: List<List<Point>>,
    val lines: List<List<Point>>,
)

/** An infraction's extra data: the path the car should have taken, and whether there is an image of it. */
data class Infraction(val legalPath: List<Point>, val hasSnapshot: Boolean)

/** Reads roundabout.json and infractions.json (tools/make_app_sample.py, roundwatch/app_feed.py). */
object RoundaboutParser {
    fun parse(id: String, data: JSONObject): Roundabout {
        val legs = data.getJSONArray("legs")
        val shapes = { key: String ->
            data.getJSONArray(key).items().map { line -> line.items().map { it.point() } }
        }
        return Roundabout(
            id = id,
            map = data.optString("map", id),
            centre = data.getJSONArray("centre").point(),
            legs = List(legs.length()) {
                val leg = legs.getJSONObject(it)
                Leg(leg.getString("name"), leg.getDouble("angle_deg").toFloat())
            },
            cameras = data.getJSONArray("cameras").items().map { it.point() },
            lanes = shapes("lanes"),
            lines = shapes("lines"),
        )
    }

    fun parseInfractions(data: JSONObject): Map<Int, Infraction> =
        data.keys().asSequence().associate { id ->
            val infraction = data.getJSONObject(id)
            id.toInt() to Infraction(
                infraction.getJSONArray("legal_path").items().map { it.point() },
                infraction.optBoolean("snapshot"),
            )
        }
}
