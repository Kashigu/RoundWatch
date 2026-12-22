package pt.roundwatch.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
import android.os.Looper
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import org.json.JSONException
import org.json.JSONObject

/** The latest picture of one camera, with where each vehicle is in it (in the picture's pixels). */
data class LiveFrame(val image: Bitmap, val boxes: List<VehicleBox>, val selected: Int?)

data class VehicleBox(val id: Int, val left: Int, val top: Int, val right: Int, val bottom: Int) {
    fun contains(x: Float, y: Float, margin: Int) =
        x >= left - margin && x <= right + margin && y >= top - margin && y <= bottom + margin

    val area get() = (right - left) * (bottom - top)
}

/** Reads the X-Boxes header of GET /api/frame: [[id, x1, y1, x2, y2], ...]. */
fun parseBoxes(json: String?): List<VehicleBox> =
    if (json.isNullOrBlank()) emptyList() else org.json.JSONArray(json).items().map {
        VehicleBox(it.getInt(0), it.getInt(1), it.getInt(2), it.getInt(3), it.getInt(4))
    }

/** What the PC has sent so far (GET /api/state of roundwatch/app_feed.py). */
data class LiveSession(
    val roundabout: Roundabout,
    val vehicles: List<VehicleResult>,
    val infractions: Map<Int, Infraction>,
    val version: Int,
)

object LiveSessionParser {
    fun parse(json: String): LiveSession {
        val state = JSONObject(json)
        val roundabout = RoundaboutParser.parse("live-${state.getString("session")}", state.getJSONObject("roundabout"))
        return LiveSession(
            roundabout = roundabout,
            vehicles = ResultsParser.parse(state.getJSONObject("compliance_results"), state.getJSONObject("tracks")),
            infractions = RoundaboutParser.parseInfractions(state.getJSONObject("infractions")),
            version = state.getInt("version"),
        )
    }
}

/**
 * Asks the PC for new verdicts every [POLL_MS] while the main screen is open. With the phone on USB,
 * `adb reverse tcp:8765 tcp:8765` makes the default address reach the PC.
 */
object LiveFeed {
    enum class Status { CONNECTING, CONNECTED, OFFLINE }

    const val DEFAULT_ADDRESS = "http://127.0.0.1:8765"
    private const val POLL_MS = 1500L
    private const val TIMEOUT_MS = 2000

    @Volatile var address = DEFAULT_ADDRESS
        set(value) {
            field = value.trim().trimEnd('/')
            session = null
            status = Status.CONNECTING
        }

    @Volatile var session: LiveSession? = null
        private set
    var status = Status.CONNECTING
        private set

    private val listeners = mutableListOf<() -> Unit>()
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadScheduledExecutor()
    private var polling: ScheduledFuture<*>? = null
    private val snapshots = mutableMapOf<String, Bitmap>()

    /** Called on the main thread whenever the session or the connection changes. */
    fun listen(listener: () -> Unit) {
        listeners += listener
        if (polling == null) polling = worker.scheduleWithFixedDelay(::poll, 0, POLL_MS, TimeUnit.MILLISECONDS)
    }

    fun stopListening(listener: () -> Unit) {
        listeners -= listener
        if (listeners.isEmpty()) {
            polling?.cancel(false)
            polling = null
        }
    }

    private fun poll() {
        val from = address
        val next = try {
            LiveSessionParser.parse(get("$from/api/state").decodeToString())
        } catch (_: IOException) {
            null
        } catch (_: JSONException) {
            null
        }
        main.post {
            if (from != address) return@post // the address changed while asking
            val changed = next?.version != session?.version || next?.roundabout?.id != session?.roundabout?.id
            val newStatus = if (next == null) Status.OFFLINE else Status.CONNECTED
            if (next != null) session = next
            if (changed || newStatus != status) {
                status = newStatus
                listeners.toList().forEach { it() }
            }
        }
    }

    /** The latest picture of [camera] (1 or 2), or null. Blocking: never on the main thread. */
    fun frame(camera: Int): LiveFrame? = try {
        open("$address/api/frame/$camera.jpg") { connection ->
            val bytes = connection.inputStream.use { it.readBytes() }
            val image = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return@open null
            LiveFrame(
                image,
                parseBoxes(connection.getHeaderField("X-Boxes")),
                connection.getHeaderField("X-Selected")?.toIntOrNull(),
            )
        }
    } catch (_: IOException) {
        null
    } catch (_: JSONException) {
        null
    }

    /** Ask the PC to draw this vehicle's paths on the video; null clears it. Blocking. */
    fun select(vehicleId: Int?) {
        try {
            get("$address/api/select?id=${vehicleId ?: ""}")
        } catch (_: IOException) {
            // The next picture shows whether it worked
        }
    }

    private fun get(url: String): ByteArray = open(url) { connection -> connection.inputStream.use { it.readBytes() } }

    private fun <T> open(url: String, read: (HttpURLConnection) -> T): T {
        val connection = URL(url).openConnection() as HttpURLConnection
        connection.connectTimeout = TIMEOUT_MS
        connection.readTimeout = TIMEOUT_MS
        try {
            if (connection.responseCode != 200) throw IOException("HTTP ${connection.responseCode}")
            return read(connection)
        } finally {
            connection.disconnect()
        }
    }

    /** The current session, read like the bundled sample. */
    val repository = object : ResultsRepository {
        override fun roundabouts() = listOfNotNull(session?.roundabout)

        override fun vehicles(roundaboutId: String) =
            session?.takeIf { it.roundabout.id == roundaboutId }?.vehicles.orEmpty()

        override fun infractions(roundaboutId: String) =
            session?.takeIf { it.roundabout.id == roundaboutId }?.infractions.orEmpty()

        override fun snapshot(roundaboutId: String, vehicleId: Int): Bitmap? {
            val key = "$roundaboutId/$vehicleId"
            synchronized(snapshots) { snapshots[key] }?.let { return it }
            val image = try {
                get("$address/api/snapshot/$vehicleId.jpg").let { BitmapFactory.decodeByteArray(it, 0, it.size) }
            } catch (_: IOException) {
                null
            } ?: return null
            synchronized(snapshots) { snapshots[key] = image }
            return image
        }
    }
}
