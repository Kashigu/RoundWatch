package pt.roundwatch.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.ceil
import kotlin.math.min

/** Column chart of counts: the value above each column and its label below the baseline. */
class ColumnsView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private var values: List<Int> = emptyList()
    private var labels: List<String> = emptyList()

    private val density = resources.displayMetrics.density
    private val column = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = color(R.color.infraction) }
    private val baseline = Paint().apply {
        color = color(R.color.outline)
        strokeWidth = density
    }
    private val valueText = text(R.color.on_background, 14f)
    private val labelText = text(R.color.on_background_soft, 12f)
    private val shape = Path()

    fun show(values: List<Int>, labels: List<String>) {
        this.values = values
        this.labels = labels
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (values.isEmpty()) return
        val top = 24 * density
        val bottom = height - 24 * density
        val slot = width.toFloat() / values.size
        val half = min(slot - 2 * density, 24 * density) / 2
        val highest = values.max().coerceAtLeast(1)
        val labelEvery = ceil(40 * density / slot).toInt() // no overlapping labels
        val radius = 4 * density

        values.forEachIndexed { i, value ->
            val x = slot * (i + 0.5f)
            if (value > 0) {
                val y = bottom - (bottom - top) * value / highest
                shape.rewind()
                shape.addRoundRect(
                    x - half, y, x + half, bottom,
                    floatArrayOf(radius, radius, radius, radius, 0f, 0f, 0f, 0f), Path.Direction.CW,
                )
                canvas.drawPath(shape, column)
                canvas.drawText(value.toString(), x, y - 6 * density, valueText)
            }
            if (i % labelEvery == 0) canvas.drawText(labels[i], x, height - 6 * density, labelText)
        }
        canvas.drawLine(0f, bottom, width.toFloat(), bottom, baseline)
    }

    private fun color(id: Int) = ContextCompat.getColor(context, id)

    private fun text(color: Int, sizeDp: Float) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color(color)
        textSize = sizeDp * density
        textAlign = Paint.Align.CENTER
    }
}
