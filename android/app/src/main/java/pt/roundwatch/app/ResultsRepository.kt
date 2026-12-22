package pt.roundwatch.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.IOException
import org.json.JSONObject

/** Where the app gets its data: the bundled sample, or the live feed from the PC ([LiveFeed]). */
interface ResultsRepository {
    fun roundabouts(): List<Roundabout>

    fun vehicles(roundaboutId: String): List<VehicleResult>

    /** The infractions' legal paths, by vehicle id. */
    fun infractions(roundaboutId: String): Map<Int, Infraction>

    /** Image of the vehicle's infraction, or null. May go to the network: never call it on the main thread. */
    fun snapshot(roundaboutId: String, vehicleId: Int): Bitmap?

    companion object {
        fun get(context: Context, live: Boolean): ResultsRepository =
            if (live) LiveFeed.repository else SampleResultsRepository(context.applicationContext)
    }
}

/** Sample results bundled in the app, made by tools/make_app_sample.py. */
class SampleResultsRepository(private val context: Context) : ResultsRepository {
    override fun roundabouts() =
        context.assets.list(FOLDER).orEmpty().sorted().map { RoundaboutParser.parse(it, read(it, "roundabout")) }

    override fun vehicles(roundaboutId: String) =
        ResultsParser.parse(read(roundaboutId, "compliance_results"), read(roundaboutId, "tracks"))

    override fun infractions(roundaboutId: String) =
        RoundaboutParser.parseInfractions(read(roundaboutId, "infractions"))

    override fun snapshot(roundaboutId: String, vehicleId: Int): Bitmap? = try {
        context.assets.open("$FOLDER/$roundaboutId/snapshots/$vehicleId.jpg").use(BitmapFactory::decodeStream)
    } catch (_: IOException) {
        null
    }

    private fun read(roundaboutId: String, name: String) = JSONObject(
        context.assets.open("$FOLDER/$roundaboutId/$name.json").bufferedReader().use { it.readText() },
    )

    private companion object {
        const val FOLDER = "roundabouts"
    }
}
