package pt.roundwatch.app

import android.content.Context
import android.net.Uri

/** Where the app gets its data. A live connection to the PC can implement this too. */
interface ResultsRepository {
    fun roundabouts(): List<Roundabout>

    fun vehicles(roundaboutId: String): List<VehicleResult>

    /** Clips of the infractions, by vehicle id. */
    fun clips(roundaboutId: String): Map<Int, Clip>

    /** Video of the vehicle's infraction, or null if there is none. */
    fun clipUri(roundaboutId: String, vehicleId: Int): Uri?
}

/** Sample results bundled in the app, made by tools/make_app_sample.py. */
class SampleResultsRepository(private val context: Context) : ResultsRepository {
    override fun roundabouts() =
        context.assets.list(FOLDER).orEmpty().sorted().map { RoundaboutParser.parse(it, read(it, "roundabout")) }

    override fun vehicles(roundaboutId: String) =
        ResultsParser.parse(read(roundaboutId, "compliance_results"), read(roundaboutId, "tracks"))

    override fun clips(roundaboutId: String) =
        RoundaboutParser.parseClips(read(roundaboutId, "clips"))

    override fun clipUri(roundaboutId: String, vehicleId: Int): Uri? {
        val id = context.resources.getIdentifier("clip_${roundaboutId}_$vehicleId", "raw", context.packageName)
        return if (id == 0) null else Uri.parse("android.resource://${context.packageName}/$id")
    }

    private fun read(roundaboutId: String, name: String) =
        context.assets.open("$FOLDER/$roundaboutId/$name.json").bufferedReader().use { it.readText() }

    private companion object {
        const val FOLDER = "roundabouts"
    }
}
