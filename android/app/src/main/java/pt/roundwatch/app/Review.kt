package pt.roundwatch.app

import android.content.Context
import androidx.core.content.edit

/** What a person decided about an infraction the system found. */
enum class Review { CONFIRMED, REJECTED }

/** The decisions, kept on this phone. An infraction without one is still to review. */
class ReviewStore(context: Context) {
    private val preferences = context.getSharedPreferences("reviews", Context.MODE_PRIVATE)

    operator fun get(roundaboutId: String, vehicleId: Int): Review? =
        preferences.getString(key(roundaboutId, vehicleId), null)?.let { saved ->
            Review.values().firstOrNull { it.name == saved }
        }

    operator fun set(roundaboutId: String, vehicleId: Int, review: Review?) = preferences.edit {
        // Storing null removes the decision
        putString(key(roundaboutId, vehicleId), review?.name)
    }

    /** The roundabout's vehicles, each with its decision. */
    fun applyTo(roundaboutId: String, vehicles: List<VehicleResult>) =
        vehicles.map { it.copy(review = get(roundaboutId, it.id)) }

    private fun key(roundaboutId: String, vehicleId: Int) = "$roundaboutId/$vehicleId"
}
