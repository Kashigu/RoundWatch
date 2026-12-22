package pt.roundwatch.app

import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import pt.roundwatch.app.databinding.ItemVehicleBinding

class VehicleAdapter(private val onClick: (VehicleResult) -> Unit) :
    RecyclerView.Adapter<VehicleAdapter.Holder>() {

    private var roundabout: Roundabout? = null
    private var items: List<VehicleResult> = emptyList()

    class Holder(val binding: ItemVehicleBinding) : RecyclerView.ViewHolder(binding.root)

    fun submit(newRoundabout: Roundabout?, newItems: List<VehicleResult>) {
        roundabout = newRoundabout
        items = newItems
        notifyDataSetChanged()
    }

    override fun getItemCount() = items.size

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
        Holder(ItemVehicleBinding.inflate(LayoutInflater.from(parent.context), parent, false))

    override fun onBindViewHolder(holder: Holder, position: Int) {
        val vehicle = items[position]
        val context = holder.itemView.context
        with(holder.binding) {
            roundabout?.let { map.show(it, vehicle.path, verdict = vehicle.verdict) }
            title.text = context.vehicleTitle(vehicle)
            subtitle.setText(vehicle.labelText())
            entry.text = context.entryText(vehicle)
            verdict.setText(vehicle.verdictText())
            verdict.setTextColor(ContextCompat.getColor(context, vehicle.verdictColor()))
            root.setOnClickListener { onClick(vehicle) }
        }
    }
}
