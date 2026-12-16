package pt.roundwatch.app

import org.json.JSONObject

/** A road at the roundabout and the direction it lies in, seen from the centre. */
data class Leg(val name: String, val angleDeg: Float)

/** Shape of a roundabout, for the top-down map. */
data class Roundabout(
    val id: String,
    val centre: Point,
    val legs: List<Leg>,
    val cameras: List<Point>,
    val lanes: List<List<Point>>,
    val lines: List<List<Point>>,
)

/** The video of an infraction: when it starts in the recording, and the path the car should have taken. */
data class Clip(val start: Float, val legalPath: List<Point>)

/** Reads roundabout.json and clips.json, made by tools/make_app_sample.py. */
object RoundaboutParser {
    fun parse(id: String, json: String): Roundabout {
        val data = JSONObject(json)
        val legs = data.getJSONArray("legs")
        val shapes = { key: String ->
            data.getJSONArray(key).items().map { line -> line.items().map { it.point() } }
        }
        return Roundabout(
            id = id,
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

    fun parseClips(json: String): Map<Int, Clip> {
        val data = JSONObject(json)
        return data.keys().asSequence().associate { id ->
            val clip = data.getJSONObject(id)
            id.toInt() to Clip(
                clip.getDouble("start").toFloat(),
                clip.getJSONArray("legal_path").items().map { it.point() },
            )
        }
    }
}
