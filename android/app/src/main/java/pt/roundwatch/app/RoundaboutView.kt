package pt.roundwatch.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * The roundabout seen from above: the path driven, the legal path under it, and where the car is at [time].
 * With [detailed] it also shows the names of the roads and the two cameras.
 */
class RoundaboutView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    var detailed = false

    /** Seconds into the recording; null hides the car. */
    var time: Float? = null
        set(value) {
            field = value
            invalidate()
        }

    private var roundabout: Roundabout? = null
    private var driven: List<TrackPoint> = emptyList()
    private var legal: List<Point> = emptyList()

    private val roadPath = Path()
    private val linesPath = Path()
    private val drivenPath = Path()
    private val legalPath = Path()
    private var scale = 1f

    private val density = resources.displayMetrics.density
    private val road = fill(R.color.map_road)
    private val line = stroke(R.color.map_line)
    private val legalPaint = stroke(R.color.legal_path)
    private val drivenPaint = stroke(R.color.infraction)
    private val car = fill(R.color.infraction)
    private val badge = fill(R.color.map_badge)
    private val halo = fill(R.color.map_background)
    private val cameraText = text(R.color.map_badge_text)
    private val legText = text(R.color.map_badge)

    fun show(
        roundabout: Roundabout,
        driven: List<TrackPoint> = emptyList(),
        legal: List<Point> = emptyList(),
        verdict: Verdict = Verdict.NOT_JUDGED,
    ) {
        this.roundabout = roundabout
        this.driven = driven
        this.legal = legal
        val color = ContextCompat.getColor(context, verdict.color())
        drivenPaint.color = color
        car.color = color
        buildPaths()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) = buildPaths()

    private fun buildPaths() {
        val shape = roundabout ?: return
        if (width == 0 || height == 0) return
        scale = min(width, height) / 2f / (if (detailed) DETAIL_RADIUS else THUMBNAIL_RADIUS)
        roadPath.rewind()
        shape.lanes.forEach { roadPath.addLine(it) }
        linesPath.rewind()
        shape.lines.forEach { linesPath.addLine(it) }
        drivenPath.rewind()
        drivenPath.addLine(driven.map { it.position })
        legalPath.rewind()
        legalPath.addLine(legal)
        // Neighbouring lanes are separate shapes: a thin outline closes the gap between them
        road.style = Paint.Style.FILL_AND_STROKE
        road.strokeWidth = 0.3f * scale
        line.strokeWidth = if (detailed) density else 0.5f * density
        legalPaint.strokeWidth = 7 * density
        drivenPaint.strokeWidth = if (detailed) 3 * density else 2 * density
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val shape = roundabout ?: return
        canvas.drawPath(roadPath, road)
        canvas.drawPath(linesPath, line)
        canvas.drawPath(legalPath, legalPaint)
        canvas.drawPath(drivenPath, drivenPaint)
        if (detailed) {
            shape.cameras.forEachIndexed { i, camera ->
                canvas.drawCircle(px(camera), py(camera), 10 * density, badge)
                canvas.drawCentred((i + 1).toString(), px(camera), py(camera), cameraText)
            }
            shape.legs.forEach { drawLegName(canvas, it) }
        }
        time?.let { positionAt(driven, it) }?.let {
            canvas.drawCircle(px(it), py(it), 9 * density, halo)
            canvas.drawCircle(px(it), py(it), 6.5f * density, car)
        }
    }

    /** The name sits on its road, at the edge of the view. */
    private fun drawLegName(canvas: Canvas, leg: Leg) {
        val angle = Math.toRadians(leg.angleDeg.toDouble())
        val name = context.legShort(leg.name)
        val margin = 18 * density
        val distance = min(
            (width / 2 - margin) / max(abs(cos(angle)), 1e-3),
            (height / 2 - margin) / max(abs(sin(angle)), 1e-3),
        )
        val x = width / 2 + (distance * cos(angle)).toFloat()
        val y = height / 2 + (distance * sin(angle)).toFloat()
        val half = max(legText.measureText(name) / 2 + 5 * density, 11 * density)
        canvas.drawRoundRect(x - half, y - 10 * density, x + half, y + 10 * density, 4 * density, 4 * density, halo)
        canvas.drawCentred(name, x, y, legText)
    }

    private fun Canvas.drawCentred(text: String, x: Float, y: Float, paint: Paint) =
        drawText(text, x, y - (paint.ascent() + paint.descent()) / 2, paint)

    private fun Path.addLine(points: List<Point>) = points.forEachIndexed { i, p ->
        if (i == 0) moveTo(px(p), py(p)) else lineTo(px(p), py(p))
    }

    private fun px(p: Point) = width / 2f + (p.x - roundabout!!.centre.x) * scale
    private fun py(p: Point) = height / 2f + (p.y - roundabout!!.centre.y) * scale

    private fun fill(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = ContextCompat.getColor(context, color)
    }

    private fun stroke(color: Int) = fill(color).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private fun text(color: Int) = fill(color).apply {
        textAlign = Paint.Align.CENTER
        textSize = 13 * density
        isFakeBoldText = true
    }

    private companion object {
        // Metres from the centre to the nearest edge of the view
        const val DETAIL_RADIUS = 42f
        const val THUMBNAIL_RADIUS = 34f
    }
}

/** Position at [time], between the two nearest points; the first or last one outside the track. */
fun positionAt(track: List<TrackPoint>, time: Float): Point? {
    val next = track.indexOfFirst { it.time >= time }
    if (next <= 0) return (if (next == 0) track.first() else track.lastOrNull())?.position
    val a = track[next - 1]
    val b = track[next]
    val share = (time - a.time) / (b.time - a.time)
    return Point(
        a.position.x + share * (b.position.x - a.position.x),
        a.position.y + share * (b.position.y - a.position.y),
    )
}
