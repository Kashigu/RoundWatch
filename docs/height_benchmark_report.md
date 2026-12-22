# All-Maps RoundWatch Benchmark: Best Map & Camera Pole Height (`6.0 m` to `15.0 m`)

Empirical evaluation across **all four available CARLA 0.9.15 + SUMO roundabout maps** (**`roundabout_2lane`**, **`roundabout_oval`**, **`roundabout_3lane`**, and **`town03`**) and **four lighting / time-of-day conditions** (**Morning**, **ClearNoon**, **Nightfall/Dusk**, and **ClearNight**), using `s101` traffic, `yolo11s.pt` at `1280×720`, and exact instance-segmentation ground truth.

> **Other repo/CARLA maps checked:** `Town01`, `Town02`, `Town04`, `Town05`, and `Town10HD` have no roundabouts; `data/sumo/simple_roundabout.xodr` (`assets/sumo/sumo.net.xml`) is an early 4-vehicle single-lane stub with no multi-lane `s101` scenario or registry entry. The four maps benchmarked here cover the complete RoundWatch roundabout suite.

---

## Best Map Verdict — Which Map Is Best?

1. **Best Overall Map for RoundWatch: `roundabout_2lane`**
   - **Highest Peak Lit-Period F1 (`0.860` at `11.5 m`)** across Morning (`0.848`), ClearNoon (`0.872`), and Nightfall (`0.860`).
   - **Highest End-to-End Lane Compliance (`95.2%` on `s101`, `98.2%` on `s102`)** in `benchmark1` Setup B (`100%` exit-count accuracy, `0` false accusations).
   - First-class registered map in `roundwatch/simulation/maps.py`, fast CARLA loading, aligned directly with the standard `11.5 m` urban pole height.
2. **Best Visibility & Peak Single-Frame Detection: `roundabout_3lane` (Runner-Up / Best Future Standard)**
   - **`100.0%` Visibility Coverage at EVERY pole height (`6–15 m`)** — its `20 m` inner island and `40 m` pole placement eliminate far-side blind spots completely.
   - **Highest ClearNoon F1 (`0.886` at `12.0 m`)**, **highest Lit-Period Composite Score (`0.8638` at `12.0 m`)**, and near-perfect precision (`0.984–1.000`), plus `93.1%` 4-class Setup B compliance. Currently experimental (`experiments/roundabout_3lane/`).
3. **Best Night & Real-World City Visuals: `town03`**
   - **Only map with active streetlights (`473` UE4 emitters):** preserves **`0.793–0.871` ClearNight F1** (`0.826` at `12.0 m`, `0.871` at `6.0 m`), whereas all three OpenDRIVE maps collapse (`0.000–0.356`) without streetlamp emitters.
   - Hardest daylight tracking (`80.7–81.0%` Setup B) because its giant concrete central monument blocks `26.9%` of cars at `6 m` and forces taller mounts (`12.0–13.5 m`).
4. **Best Stress-Test for Rule Generalization: `roundabout_oval`**
   - Off-origin (`(150, 90)`), skewed `55°` ellipse, narrower `3.5 m` lanes; scores `0.826` lit F1 at `11.5 m` and `90.5–93.0%` Setup B accuracy — confirms RoundWatch works outside neat circles.

---

## Height & Time-of-Day Key Takeaways (`6.0 m – 15.0 m`)

- **4-Map Combined Optimal Height:** Averaged equally across all 4 maps in lit conditions, **`12.0 m`** is #1 on both **Mean Lit F1 (`0.832`)** and **Mean Lit Composite Score (`0.8364`)**, with **`11.5 m`** right alongside (`0.829` F1 / `0.8339` score). On open OpenDRIVE layouts, `10.0–12.0 m` (real-world urban average `8–12 m`, centered at `11.5–12.0 m`) wins cleanly; only `town03` shifts to `13.5 m` to clear its brutalist central sculpture.
- **Morning vs. Nightfall:** Across all 4 maps in the `11.5–13.5 m` band, **Nightfall (`4°` sun + headlights) beats or rivals low-angle Morning sun (`15°`)** on the three 2-lane/city maps (`roundabout_2lane`: `0.860` vs `0.848` at `11.5 m`; `roundabout_oval`: `0.840` vs `0.809` at `11.5 m`; `town03`: `0.856` vs `0.844` at `13.5 m`), while on wide `roundabout_3lane` Morning edges ahead (`0.855` at `10 m` vs `0.842` Nightfall at `11.5 m`).
- **When ClearNight is averaged in (`All-4-Mean`):** **`6.0 m`** leads because OpenDRIVE props lack light emitters, slightly favoring low mounts at pitch-dark night (`0.144–0.356` vs `0.000–0.127`).

---

## 1. All 4 Maps Head-to-Head Ranking

| Rank / Map | Streetlights | Obstacles | Best Lit Height | Lit-Mean F1 (Best) | Lit-Mean Composite | ClearNoon Peak F1 | ClearNight Peak F1 | ClearNoon Vis Cov (at Best H) | End-to-End Compliance (Setup B) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 Overall — **`roundabout_2lane`** | No (`0`) | Low statue + small bushes | **`11.5 m`** | **`0.860`** @ `11.5 m` | **`0.8475`** | `0.872` | `0.356` @ `6.0 m` | `89.4%` | 95.2% (s101) / 98.2% (s102) |
| #2 Best Vis — **`roundabout_3lane`** *(Exp.)* | No (`0`) | Wide 20 m island, zero ring occlusion | **`12.0 m`** | **`0.855`** @ `12.0 m` | **`0.8638`** | `0.886` | `0.144` @ `6.0 m` | `100.0%` | 93.1% (s101, 4-class) |
| #3 Stress Test — **`roundabout_oval`** | No (`0`) | Oval fountain + perimeter cypresses | **`11.5 m`** | **`0.826`** @ `11.5 m` | **`0.8247`** | `0.829` | `0.282` @ `6.0 m` | `90.9%` | 90.5% (s101) / 93.0% (s102) |
| #4 Best Night/Realism — **`town03`** | Yes (`473`) | Tall brutalist concrete monument | **`13.5 m`** | **`0.852`** @ `13.5 m` | **`0.8509`** | `0.857` | `0.871` @ `6.0 m` | `95.5%` | 81.0% (s101) / 80.7% (s102) |

![All 4 Maps Detection F1 by Time of Day](benchmark_results/height_benchmark/height_f1_by_time_of_day.png)

---

## 2. Real-World Pole Band (`8–12 m`) Across All 4 Maps

| Height (m) | Pitch | 2-Lane Lit F1 | Oval Lit F1 | 3-Lane Lit F1 | Town03 Lit F1 | **4-Map Lit F1** | Town03 ClearNight | 4-Map Vis Cov | Sway (0.5° gust) | **4-Map Lit Score** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6.0 m | -15.5° | 0.757 | 0.775 | 0.797 | 0.849 | 0.795 | 0.871 | 86.3% | 6.4 cm | 0.7924 |
| 8.0 m | -20.3° | 0.790 | 0.797 | 0.814 | 0.825 | 0.806 | 0.835 | 88.9% | 8.5 cm | 0.8072 |
| 10.0 m | -24.8° | 0.825 | 0.816 | 0.851 | 0.787 | 0.820 | 0.802 | 91.7% | 10.6 cm | 0.8225 |
| **11.5 m** | -28.0° | 0.860 | 0.826 | 0.851 | 0.780 | **0.829** | 0.795 | 93.6% | 12.2 cm | **0.8339** |
| **12.0 m** | -29.0° | 0.835 | 0.822 | 0.855 | 0.818 | **0.832** | 0.826 | 94.0% | 12.7 cm | **0.8364** |
| 13.5 m | -32.0° | 0.812 | 0.798 | 0.824 | 0.852 | 0.821 | 0.824 | 94.0% | 14.3 cm | 0.8300 |
| 15.0 m | -34.7° | 0.782 | 0.767 | 0.786 | 0.791 | 0.781 | 0.793 | 94.6% | 15.9 cm | 0.8059 |

![4-Map Composite Score and Mean F1](benchmark_results/height_benchmark/height_multimap_composite.png)

---

## 3. Physical Trade-offs Across Maps (Visibility, Vehicle Pixels, 3D Error, Sway)

![4-Map Geometric Trade-offs Across Heights](benchmark_results/height_benchmark/height_tradeoff_metrics.png)

---

## 4. Visual Comparison Across All 4 Maps (South Camera)

![All 4 Maps South Camera Visual Comparison](benchmark_results/height_benchmark/height_visual_grid.png)

---

## 5. Complete Per-Map Matrices (Time of Day × Height)

### 5.1 `roundabout_2lane` — 2-Lane Circular (OpenDRIVE, No Streetlights)

| Time of Day | Height | Pitch | Precision | Recall | F1 Score | Car Recall | Visibility | Mean Box | Median Err | P90 Err | Composite Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | 6.0 m | -15.5° | 0.974 | 0.633 | 0.768 | 0.624 | 85.9% | 4599 px² | 1.07 m | 1.56 m | 0.7758 |
| Morning | 8.0 m | -20.3° | 0.964 | 0.640 | 0.769 | 0.658 | 88.2% | 3983 px² | 1.03 m | 1.48 m | 0.7830 |
| Morning | 10.0 m | -24.8° | 0.967 | 0.685 | 0.802 | 0.691 | 89.4% | 3614 px² | 1.03 m | 1.45 m | 0.8063 |
| Morning | **11.5 m** | -28.0° | 0.979 | 0.748 | **0.848** | 0.764 | 89.4% | 3409 px² | 0.93 m | 1.43 m | **0.8403** |
| Morning | 12.0 m | -29.0° | 0.988 | 0.669 | 0.798 | 0.683 | 89.4% | 3346 px² | 0.96 m | 1.42 m | 0.8066 |
| Morning | 13.5 m | -32.0° | 0.976 | 0.630 | 0.766 | 0.642 | 89.4% | 3168 px² | 0.98 m | 1.43 m | 0.7847 |
| Morning | 15.0 m | -34.7° | 0.964 | 0.628 | 0.761 | 0.640 | 89.4% | 2960 px² | 0.90 m | 1.31 m | 0.7843 |
| ClearNoon | 6.0 m | -15.5° | 0.960 | 0.600 | 0.739 | 0.598 | 85.9% | 4599 px² | 1.05 m | 1.57 m | 0.7574 |
| ClearNoon | 8.0 m | -20.3° | 0.955 | 0.672 | 0.789 | 0.692 | 88.2% | 3983 px² | 1.08 m | 1.49 m | 0.7939 |
| ClearNoon | 10.0 m | -24.8° | 0.970 | 0.756 | 0.850 | 0.772 | 89.4% | 3614 px² | 1.05 m | 1.45 m | 0.8369 |
| ClearNoon | **11.5 m** | -28.0° | 0.953 | 0.803 | **0.872** | 0.821 | 89.4% | 3409 px² | 0.94 m | 1.42 m | **0.8551** |
| ClearNoon | 12.0 m | -29.0° | 0.962 | 0.795 | 0.871 | 0.813 | 89.4% | 3346 px² | 0.97 m | 1.38 m | 0.8532 |
| ClearNoon | 13.5 m | -32.0° | 0.960 | 0.756 | 0.846 | 0.772 | 89.4% | 3168 px² | 0.97 m | 1.33 m | 0.8370 |
| ClearNoon | 15.0 m | -34.7° | 0.947 | 0.698 | 0.804 | 0.712 | 89.4% | 2960 px² | 0.90 m | 1.38 m | 0.8123 |
| Nightfall | 6.0 m | -15.5° | 0.987 | 0.625 | 0.765 | 0.632 | 85.9% | 4599 px² | 1.10 m | 1.67 m | 0.7731 |
| Nightfall | 8.0 m | -20.3° | 0.989 | 0.688 | 0.811 | 0.708 | 88.2% | 3983 px² | 1.06 m | 1.49 m | 0.8093 |
| Nightfall | 10.0 m | -24.8° | 0.939 | 0.732 | 0.823 | 0.748 | 89.4% | 3614 px² | 0.94 m | 1.43 m | 0.8234 |
| Nightfall | **11.5 m** | -28.0° | 0.970 | 0.772 | **0.860** | 0.789 | 89.4% | 3409 px² | 0.94 m | 1.40 m | **0.8472** |
| Nightfall | 12.0 m | -29.0° | 0.959 | 0.740 | 0.836 | 0.756 | 89.4% | 3346 px² | 0.93 m | 1.38 m | 0.8319 |
| Nightfall | 13.5 m | -32.0° | 0.968 | 0.717 | 0.824 | 0.732 | 89.4% | 3168 px² | 0.99 m | 1.36 m | 0.8219 |
| Nightfall | 15.0 m | -34.7° | 0.945 | 0.667 | 0.782 | 0.680 | 89.4% | 2960 px² | 0.93 m | 1.38 m | 0.7970 |
| ClearNight | **6.0 m** | -15.5° | 1.000 | 0.217 | **0.356** | 0.222 | 85.9% | 4599 px² | 1.06 m | 1.58 m | **0.5087** |
| ClearNight | 8.0 m | -20.3° | 0.917 | 0.088 | 0.161 | 0.092 | 88.2% | 3983 px² | 1.16 m | 1.78 m | 0.3829 |
| ClearNight | 10.0 m | -24.8° | 0.857 | 0.047 | 0.090 | 0.049 | 89.4% | 3614 px² | 0.84 m | 1.50 m | 0.3502 |
| ClearNight | 11.5 m | -28.0° | 1.000 | 0.016 | 0.031 | 0.016 | 89.4% | 3409 px² | 0.60 m | 0.69 m | 0.3216 |
| ClearNight | 12.0 m | -29.0° | 1.000 | 0.024 | 0.046 | 0.024 | 89.4% | 3346 px² | 1.03 m | 1.05 m | 0.3152 |
| ClearNight | 13.5 m | -32.0° | 1.000 | 0.016 | 0.031 | 0.016 | 89.4% | 3168 px² | 0.75 m | 0.86 m | 0.3157 |
| ClearNight | 15.0 m | -34.7° | 1.000 | 0.039 | 0.075 | 0.040 | 89.4% | 2960 px² | 1.03 m | 1.42 m | 0.3336 |

### 5.2 `roundabout_oval` — 2-Lane Oval Skewed (OpenDRIVE, No Streetlights)

| Time of Day | Height | Pitch | Precision | Recall | F1 Score | Car Recall | Visibility | Mean Box | Median Err | P90 Err | Composite Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | 6.0 m | -15.5° | 0.988 | 0.640 | 0.777 | 0.650 | 86.4% | 4650 px² | 1.16 m | 1.75 m | 0.7795 |
| Morning | 8.0 m | -20.3° | 0.978 | 0.669 | 0.794 | 0.672 | 89.8% | 4152 px² | 1.09 m | 1.67 m | 0.8001 |
| Morning | 10.0 m | -24.8° | 0.989 | 0.647 | 0.782 | 0.648 | 90.9% | 3848 px² | 1.07 m | 1.61 m | 0.7950 |
| Morning | **11.5 m** | -28.0° | 0.959 | 0.699 | **0.809** | 0.703 | 90.9% | 3683 px² | 1.03 m | 1.55 m | **0.8138** |
| Morning | 12.0 m | -29.0° | 0.958 | 0.684 | 0.798 | 0.688 | 90.9% | 3617 px² | 0.98 m | 1.51 m | 0.8090 |
| Morning | 13.5 m | -32.0° | 0.957 | 0.662 | 0.782 | 0.664 | 90.9% | 3408 px² | 0.97 m | 1.47 m | 0.7987 |
| Morning | 15.0 m | -34.7° | 0.975 | 0.582 | 0.729 | 0.597 | 92.0% | 3197 px² | 0.97 m | 1.47 m | 0.7665 |
| ClearNoon | 6.0 m | -15.5° | 1.000 | 0.616 | 0.762 | 0.625 | 86.4% | 4650 px² | 1.15 m | 1.76 m | 0.7705 |
| ClearNoon | 8.0 m | -20.3° | 0.979 | 0.708 | 0.821 | 0.720 | 89.8% | 4152 px² | 1.11 m | 1.65 m | 0.8171 |
| ClearNoon | 10.0 m | -24.8° | 0.979 | 0.707 | 0.821 | 0.711 | 90.9% | 3848 px² | 1.06 m | 1.60 m | 0.8207 |
| ClearNoon | **11.5 m** | -28.0° | 0.960 | 0.729 | **0.829** | 0.734 | 90.9% | 3683 px² | 1.04 m | 1.52 m | **0.8267** |
| ClearNoon | 12.0 m | -29.0° | 0.941 | 0.714 | 0.812 | 0.734 | 90.9% | 3617 px² | 0.97 m | 1.48 m | 0.8182 |
| ClearNoon | 13.5 m | -32.0° | 0.978 | 0.677 | 0.800 | 0.695 | 90.9% | 3408 px² | 0.93 m | 1.43 m | 0.8118 |
| ClearNoon | 15.0 m | -34.7° | 0.966 | 0.634 | 0.766 | 0.651 | 92.0% | 3197 px² | 0.98 m | 1.50 m | 0.7899 |
| Nightfall | 6.0 m | -15.5° | 1.000 | 0.648 | 0.786 | 0.650 | 86.4% | 4650 px² | 1.21 m | 1.79 m | 0.7842 |
| Nightfall | 8.0 m | -20.3° | 0.988 | 0.638 | 0.776 | 0.648 | 89.8% | 4152 px² | 1.16 m | 1.72 m | 0.7858 |
| Nightfall | 10.0 m | -24.8° | 0.990 | 0.737 | 0.845 | 0.742 | 90.9% | 3848 px² | 1.05 m | 1.58 m | 0.8367 |
| Nightfall | 11.5 m | -28.0° | 0.990 | 0.729 | 0.840 | 0.734 | 90.9% | 3683 px² | 1.04 m | 1.56 m | 0.8337 |
| Nightfall | **12.0 m** | -29.0° | 0.981 | 0.759 | **0.856** | 0.766 | 90.9% | 3617 px² | 0.98 m | 1.46 m | **0.8463** |
| Nightfall | 13.5 m | -32.0° | 0.941 | 0.714 | 0.812 | 0.727 | 90.9% | 3408 px² | 0.97 m | 1.50 m | 0.8182 |
| Nightfall | 15.0 m | -34.7° | 0.989 | 0.679 | 0.805 | 0.690 | 92.0% | 3197 px² | 1.00 m | 1.47 m | 0.8151 |
| ClearNight | **6.0 m** | -15.5° | 0.875 | 0.168 | **0.282** | 0.175 | 86.4% | 4650 px² | 1.17 m | 1.78 m | **0.4575** |
| ClearNight | 8.0 m | -20.3° | 0.947 | 0.139 | 0.242 | 0.144 | 89.8% | 4152 px² | 0.76 m | 1.27 m | 0.4532 |
| ClearNight | 10.0 m | -24.8° | 1.000 | 0.060 | 0.114 | 0.062 | 90.9% | 3848 px² | 0.67 m | 1.01 m | 0.3755 |
| ClearNight | 11.5 m | -28.0° | 1.000 | 0.068 | 0.127 | 0.070 | 90.9% | 3683 px² | 0.65 m | 0.84 m | 0.3849 |
| ClearNight | 12.0 m | -29.0° | 1.000 | 0.068 | 0.127 | 0.070 | 90.9% | 3617 px² | 0.61 m | 1.01 m | 0.3866 |
| ClearNight | 13.5 m | -32.0° | 1.000 | 0.068 | 0.127 | 0.070 | 90.9% | 3408 px² | 0.62 m | 2.23 m | 0.3860 |
| ClearNight | 15.0 m | -34.7° | 1.000 | 0.045 | 0.086 | 0.046 | 92.0% | 3197 px² | 0.60 m | 0.95 m | 0.3626 |

### 5.3 `roundabout_3lane` — 3-Lane Circular (Exp. OpenDRIVE, No Streetlights)

| Time of Day | Height | Pitch | Precision | Recall | F1 Score | Car Recall | Visibility | Mean Box | Median Err | P90 Err | Composite Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | 6.0 m | -15.5° | 0.991 | 0.671 | 0.800 | 0.671 | 100.0% | 3218 px² | 0.97 m | 1.74 m | 0.8285 |
| Morning | 8.0 m | -20.3° | 0.983 | 0.701 | 0.819 | 0.701 | 100.0% | 2644 px² | 0.92 m | 1.61 m | 0.8423 |
| Morning | **10.0 m** | -24.8° | 0.992 | 0.751 | **0.855** | 0.751 | 100.0% | 2470 px² | 0.99 m | 1.45 m | **0.8636** |
| Morning | 11.5 m | -28.0° | 0.984 | 0.721 | 0.832 | 0.721 | 100.0% | 2383 px² | 0.97 m | 1.48 m | 0.8495 |
| Morning | 12.0 m | -29.0° | 1.000 | 0.733 | 0.846 | 0.733 | 100.0% | 2356 px² | 0.97 m | 1.50 m | 0.8584 |
| Morning | 13.5 m | -32.0° | 1.000 | 0.661 | 0.796 | 0.661 | 100.0% | 2233 px² | 0.94 m | 1.37 m | 0.8268 |
| Morning | 15.0 m | -34.7° | 1.000 | 0.621 | 0.766 | 0.621 | 100.0% | 2135 px² | 0.88 m | 1.30 m | 0.8099 |
| ClearNoon | 6.0 m | -15.5° | 1.000 | 0.677 | 0.808 | 0.677 | 100.0% | 3218 px² | 1.07 m | 1.71 m | 0.8299 |
| ClearNoon | 8.0 m | -20.3° | 1.000 | 0.707 | 0.829 | 0.707 | 100.0% | 2644 px² | 0.99 m | 1.59 m | 0.8463 |
| ClearNoon | 10.0 m | -24.8° | 1.000 | 0.782 | 0.878 | 0.782 | 100.0% | 2470 px² | 0.98 m | 1.52 m | 0.8787 |
| ClearNoon | 11.5 m | -28.0° | 1.000 | 0.782 | 0.878 | 0.782 | 100.0% | 2383 px² | 0.92 m | 1.47 m | 0.8808 |
| ClearNoon | **12.0 m** | -29.0° | 0.993 | 0.800 | **0.886** | 0.800 | 100.0% | 2356 px² | 0.96 m | 1.44 m | **0.8849** |
| ClearNoon | 13.5 m | -32.0° | 1.000 | 0.720 | 0.837 | 0.720 | 100.0% | 2233 px² | 0.94 m | 1.45 m | 0.8541 |
| ClearNoon | 15.0 m | -34.7° | 0.992 | 0.686 | 0.811 | 0.686 | 100.0% | 2135 px² | 0.90 m | 1.29 m | 0.8383 |
| Nightfall | 6.0 m | -15.5° | 1.000 | 0.645 | 0.784 | 0.645 | 100.0% | 3218 px² | 1.03 m | 1.71 m | 0.8163 |
| Nightfall | 8.0 m | -20.3° | 1.000 | 0.658 | 0.794 | 0.658 | 100.0% | 2644 px² | 1.07 m | 1.60 m | 0.8212 |
| Nightfall | 10.0 m | -24.8° | 1.000 | 0.697 | 0.821 | 0.697 | 100.0% | 2470 px² | 1.01 m | 1.57 m | 0.8412 |
| Nightfall | **11.5 m** | -28.0° | 1.000 | 0.727 | **0.842** | 0.727 | 100.0% | 2383 px² | 0.94 m | 1.42 m | **0.8572** |
| Nightfall | 12.0 m | -29.0° | 0.984 | 0.721 | 0.832 | 0.721 | 100.0% | 2356 px² | 1.01 m | 1.47 m | 0.8480 |
| Nightfall | 13.5 m | -32.0° | 0.992 | 0.726 | 0.839 | 0.726 | 100.0% | 2233 px² | 0.96 m | 1.39 m | 0.8541 |
| Nightfall | 15.0 m | -34.7° | 1.000 | 0.639 | 0.780 | 0.639 | 100.0% | 2135 px² | 0.94 m | 1.33 m | 0.8166 |
| ClearNight | **6.0 m** | -15.5° | 1.000 | 0.077 | **0.144** | 0.077 | 100.0% | 3218 px² | 0.72 m | 1.43 m | **0.4115** |
| ClearNight | 8.0 m | -20.3° | 1.000 | 0.061 | 0.115 | 0.061 | 100.0% | 2644 px² | 1.26 m | 2.87 m | 0.3732 |
| ClearNight | 10.0 m | -24.8° | 1.000 | 0.024 | 0.047 | 0.024 | 100.0% | 2470 px² | 1.07 m | 2.56 m | 0.3356 |
| ClearNight | 11.5 m | -28.0° | 0.667 | 0.012 | 0.024 | 0.012 | 100.0% | 2383 px² | 0.77 m | 1.03 m | 0.3314 |
| ClearNight | 12.0 m | -29.0° | 1.000 | 0.024 | 0.047 | 0.024 | 100.0% | 2356 px² | 1.31 m | 1.68 m | 0.3278 |
| ClearNight | 13.5 m | -32.0° | 1.000 | 0.006 | 0.012 | 0.006 | 100.0% | 2233 px² | 0.47 m | 0.47 m | 0.3360 |
| ClearNight | 15.0 m | -34.7° | 0.000 | 0.000 | 0.000 | 0.000 | 100.0% | 2135 px² | 99.00 m | 99.00 m | 0.2000 |

### 5.4 `town03` — Town03 City (UE4, 473 Streetlights)

| Time of Day | Height | Pitch | Precision | Recall | F1 Score | Car Recall | Visibility | Mean Box | Median Err | P90 Err | Composite Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morning | **6.0 m** | -15.5° | 0.912 | 0.812 | **0.860** | 0.823 | 73.1% | 2742 px² | 1.25 m | 1.82 m | **0.8038** |
| Morning | 8.0 m | -20.3° | 0.800 | 0.800 | 0.800 | 0.809 | 77.6% | 3192 px² | 1.12 m | 1.70 m | 0.7786 |
| Morning | 10.0 m | -24.8° | 0.776 | 0.728 | 0.752 | 0.744 | 86.6% | 3094 px² | 1.10 m | 1.60 m | 0.7655 |
| Morning | 11.5 m | -28.0° | 0.831 | 0.758 | 0.793 | 0.761 | 94.0% | 2938 px² | 1.08 m | 1.50 m | 0.8083 |
| Morning | 12.0 m | -29.0° | 0.854 | 0.761 | 0.805 | 0.764 | 95.5% | 2958 px² | 1.12 m | 1.57 m | 0.8173 |
| Morning | 13.5 m | -32.0° | 0.901 | 0.793 | 0.844 | 0.798 | 95.5% | 3014 px² | 1.05 m | 1.53 m | 0.8454 |
| Morning | 15.0 m | -34.7° | 0.905 | 0.698 | 0.788 | 0.699 | 97.0% | 2843 px² | 0.99 m | 1.49 m | 0.8140 |
| ClearNoon | 6.0 m | -15.5° | 0.911 | 0.797 | 0.850 | 0.806 | 73.1% | 2742 px² | 1.25 m | 1.76 m | 0.7977 |
| ClearNoon | 8.0 m | -20.3° | 0.849 | 0.800 | 0.824 | 0.809 | 77.6% | 3192 px² | 1.05 m | 1.65 m | 0.7962 |
| ClearNoon | 10.0 m | -24.8° | 0.816 | 0.765 | 0.790 | 0.782 | 86.6% | 3094 px² | 1.09 m | 1.64 m | 0.7908 |
| ClearNoon | 11.5 m | -28.0° | 0.833 | 0.714 | 0.769 | 0.727 | 94.0% | 2938 px² | 1.01 m | 1.52 m | 0.7950 |
| ClearNoon | 12.0 m | -29.0° | 0.873 | 0.750 | 0.807 | 0.753 | 95.5% | 2958 px² | 1.09 m | 1.56 m | 0.8200 |
| ClearNoon | **13.5 m** | -32.0° | 0.904 | 0.815 | **0.857** | 0.820 | 95.5% | 3014 px² | 0.99 m | 1.51 m | **0.8561** |
| ClearNoon | 15.0 m | -34.7° | 0.904 | 0.688 | 0.781 | 0.699 | 97.0% | 2843 px² | 1.07 m | 1.50 m | 0.8067 |
| Nightfall | 6.0 m | -15.5° | 0.867 | 0.812 | 0.839 | 0.823 | 73.1% | 2742 px² | 1.18 m | 1.88 m | 0.7925 |
| Nightfall | 8.0 m | -20.3° | 0.845 | 0.857 | 0.851 | 0.868 | 77.6% | 3192 px² | 1.11 m | 1.68 m | 0.8120 |
| Nightfall | 10.0 m | -24.8° | 0.825 | 0.815 | 0.820 | 0.833 | 86.6% | 3094 px² | 1.07 m | 1.74 m | 0.8111 |
| Nightfall | 11.5 m | -28.0° | 0.855 | 0.714 | 0.778 | 0.727 | 94.0% | 2938 px² | 1.07 m | 1.53 m | 0.7992 |
| Nightfall | 12.0 m | -29.0° | 0.872 | 0.815 | 0.843 | 0.820 | 95.5% | 2958 px² | 1.11 m | 1.58 m | 0.8424 |
| Nightfall | **13.5 m** | -32.0° | 0.914 | 0.804 | **0.856** | 0.809 | 95.5% | 3014 px² | 1.10 m | 1.51 m | **0.8511** |
| Nightfall | 15.0 m | -34.7° | 0.931 | 0.708 | 0.805 | 0.710 | 97.0% | 2843 px² | 1.12 m | 1.55 m | 0.8205 |
| ClearNight | **6.0 m** | -15.5° | 0.900 | 0.844 | **0.871** | 0.855 | 73.1% | 2742 px² | 1.15 m | 1.83 m | **0.8146** |
| ClearNight | 8.0 m | -20.3° | 0.841 | 0.829 | 0.835 | 0.838 | 77.6% | 3192 px² | 1.02 m | 1.61 m | 0.8043 |
| ClearNight | 10.0 m | -24.8° | 0.829 | 0.778 | 0.802 | 0.795 | 86.6% | 3094 px² | 1.04 m | 1.59 m | 0.8010 |
| ClearNight | 11.5 m | -28.0° | 0.850 | 0.747 | 0.795 | 0.761 | 94.0% | 2938 px² | 1.08 m | 1.54 m | 0.8097 |
| ClearNight | 12.0 m | -29.0° | 0.887 | 0.772 | 0.826 | 0.775 | 95.5% | 2958 px² | 1.06 m | 1.56 m | 0.8331 |
| ClearNight | 13.5 m | -32.0° | 0.897 | 0.761 | 0.824 | 0.764 | 95.5% | 3014 px² | 1.04 m | 1.47 m | 0.8324 |
| ClearNight | 15.0 m | -34.7° | 0.918 | 0.698 | 0.793 | 0.699 | 97.0% | 2843 px² | 1.09 m | 1.51 m | 0.8138 |

---

## 6. Methodology & Raw Files

- **Maps:** `roundabout_2lane` (`(0, ±30)`, `r=60 m`), `roundabout_oval` (`(144.73, 60.10)` / `(155.27, 119.90)`, `r=60 m`), `roundabout_3lane` (`(0, ±40)`, `r=55 m` eval ROI), `town03` (`(0.71, -26.2)` / `(-2.31, 27.2)`, `r=45 m` eval ROI, `473` UE4 streetlights).
- **Traffic & Detector:** SUMO `s101` (`19` snapshots `t = 12s–84s`), dual `1280×720` cameras (`FOV=90°`), `yolo11s.pt` (`imgsz=1280`, `conf=0.25`, IoU `>= 0.40`).
- **Compliance References:** Setup B end-to-end scores from [`docs/benchmark_results/benchmark1/phase1_results.md`](benchmark_results/benchmark1/phase1_results.md) and [`experiments/roundabout_3lane/README.md`](../experiments/roundabout_3lane/README.md).
- **Raw Data JSONs:** [`height_roundabout_2lane.json`](benchmark_results/height_benchmark/height_roundabout_2lane.json), [`height_roundabout_oval.json`](benchmark_results/height_benchmark/height_roundabout_oval.json), [`height_roundabout_3lane.json`](benchmark_results/height_benchmark/height_roundabout_3lane.json), [`height_town03.json`](benchmark_results/height_benchmark/height_town03.json).
