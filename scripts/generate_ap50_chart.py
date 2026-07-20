"""Generate AP50 bar chart for professor presentation."""
import matplotlib.pyplot as plt
import numpy as np

# Per-class AP50 data from validation
# Format: (class_id, class_name, ap50)
AP50_DATA = [
    (0, "front_bumper", 0.973),
    (1, "rear_bumper", 0.958),
    (2, "hood", 0.974),
    (3, "trunk", 0.841),
    (4, "front_door", 0.962),
    (5, "rear_door", 0.956),
    (6, "front_light", 0.941),
    (7, "rear_light", 0.915),
    (8, "front_windshield", 0.980),
    (9, "rear_windshield", 0.955),
    (10, "wheel", 0.497),
    (11, "mirror", 0.920),
    (12, "grille", 0.995),
    (13, "window_regulator", 0.957),
    (14, "water_pump", 0.994),
    (15, "thermostat", 0.988),
    (16, "taillights", 0.979),
    (17, "starter", 0.994),
    (18, "torque_converter", 0.993),
    (19, "radio", 0.984),
    (20, "radiator_hose", 0.954),
    (21, "overflow_tank", 0.977),
    (22, "radiator_fan", 0.979),
    (23, "oil_filter", 0.990),
    (24, "oil_pressure_sensor", 0.991),
    (25, "valve_lifter", 0.993),
    (26, "oxygen_sensor", 0.983),
    (27, "oil_pan", 0.986),
    (28, "radiator", 0.995),
    (29, "pressure_plate", 0.994),
    (30, "piston", 0.960),
    (31, "muffler", 0.982),
    (32, "lower_control_arm", 0.993),
    (33, "instrument_cluster", 0.936),
    (34, "gas_cap", 0.994),
    (35, "engine_valve", 0.981),
    (36, "vacuum_brake_booster", 0.992),
    (37, "fuse_box", 0.983),
    (38, "headlights", 0.956),
    (39, "ignition_coil", 0.970),
    (40, "fuel_injector", 0.973),
    (41, "idler_arm", 0.976),
    (42, "leaf_spring", 0.969),
    (43, "engine_block", 0.952),
    (44, "distributor", 0.981),
    (45, "camshaft", 0.989),
    (46, "brake_pad", 0.993),
    (47, "transmission", 0.992),
    (48, "brake_rotor", 0.984),
    (49, "carberator", 0.989),
    (50, "crankshaft", 0.994),
    (51, "coil_spring", 0.975),
    (52, "brake_caliper", 0.985),
    (53, "clutch_plate", 0.977),
    (54, "cylinder_head", 0.987),
    (55, "battery", 0.993),
    (56, "air_compressor", 0.990),
    (57, "alternator", 0.993),
    (58, "rim", 0.934),
    (59, "spark_plug", 0.962),
    (60, "side_mirror", 0.960),
    (61, "shift_knob", 0.985),
    (62, "spoiler", 0.995),
    (63, "air_filter", 0.757),
    (64, "bearing", 0.540),
]

# Sort by AP50 for better visualization
AP50_DATA.sort(key=lambda x: x[2])

class_names = [d[1] for d in AP50_DATA]
ap50_values = [d[2] * 100 for d in AP50_DATA]

# Color coding
colors = []
for ap in ap50_values:
    if ap >= 95:
        colors.append("#2ecc71")  # Green (Excellent)
    elif ap >= 90:
        colors.append("#3498db")  # Blue (Strong)
    elif ap >= 70:
        colors.append("#f39c12")  # Orange (Moderate)
    elif ap >= 50:
        colors.append("#e67e22")  # Dark orange (Weak)
    else:
        colors.append("#e74c3c")  # Red (Very Weak)

# Highlight wheel/rim and dead classes
for i, name in enumerate(class_names):
    if name in ("wheel", "rim"):
        colors[i] = "#9b59b6"  # Purple for overlap pair

fig, ax = plt.subplots(figsize=(10, 16))
bars = ax.barh(range(len(class_names)), ap50_values, color=colors, edgecolor="white", linewidth=0.5)

# Add value labels
for i, (bar, val) in enumerate(zip(bars, ap50_values)):
    ax.text(val + 1, i, f"{val:.1f}", va="center", fontsize=7, color="#333")

ax.set_yticks(range(len(class_names)))
ax.set_yticklabels(class_names, fontsize=8)
ax.set_xlabel("AP50 (%)", fontsize=12)
ax.set_title("YOLOv8m Per-Class Detection Performance (Validation Set)\n65 Automotive Part Classes", fontsize=14, fontweight="bold")
ax.set_xlim(0, 105)
ax.axvline(x=95, color="green", linestyle="--", alpha=0.3, label="Excellent (95%)")
ax.axvline(x=70, color="orange", linestyle="--", alpha=0.3, label="Moderate (70%)")

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#2ecc71", label="Excellent (≥95%)"),
    Patch(facecolor="#3498db", label="Strong (90-95%)"),
    Patch(facecolor="#f39c12", label="Moderate (70-90%)"),
    Patch(facecolor="#e67e22", label="Weak (50-70%)"),
    Patch(facecolor="#e74c3c", label="Very Weak (<50%)"),
    Patch(facecolor="#9b59b6", label="Wheel/Rim Overlap"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("ap50_per_class.png", dpi=200, bbox_inches="tight")
print("Chart saved to: ap50_per_class.png")

# Also generate a summary table
print("\n" + "=" * 50)
print("SUMMARY STATISTICS")
print("=" * 50)
excellent = sum(1 for v in ap50_values if v >= 95)
strong = sum(1 for v in ap50_values if 90 <= v < 95)
moderate = sum(1 for v in ap50_values if 70 <= v < 90)
weak = sum(1 for v in ap50_values if 50 <= v < 70)
very_weak = sum(1 for v in ap50_values if v < 50)
print(f"Excellent (≥95%):  {excellent} classes")
print(f"Strong (90-95%):   {strong} classes")
print(f"Moderate (70-90%): {moderate} classes")
print(f"Weak (50-70%):     {weak} classes")
print(f"Very Weak (<50%):  {very_weak} classes")
print(f"Overall mAP50:     {np.mean(ap50_values):.2f}%")
