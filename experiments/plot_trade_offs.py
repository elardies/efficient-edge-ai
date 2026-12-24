from pathlib import Path
import json
import matplotlib.pyplot as plt

# PROJECT FOLDERS
project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"
figures_dir = project_dir / "figures"
figures_dir.mkdir(exist_ok=True)


# LOAD RESULTS
def load_results(filename):
    with open(results_dir / filename, "r") as f:
        return json.load(f)["models"]


test_scores = load_results("test_set_results.json")
latencies = load_results("latency_results.json")
quantization = load_results("quantization_int8_results.json")


# COLLECT ACCURACY, SIZE AND SPEED FOR EACH MODEL
rows = []

for architecture, sizes in quantization.items():
    for version, prefix in (("32-bit", "float"), ("8-bit", "int8")):
        name = f"{architecture} {version}"
        checkpoint = sizes[f"{prefix}_checkpoint"]

        # All three results files must describe the same checkpoint
        for results in (test_scores, latencies):
            if results[name]["checkpoint"] != checkpoint:
                raise SystemExit(f"Results for {name} use different checkpoints.")

        rows.append({
            "name": name,
            "architecture": architecture,
            "accuracy": test_scores[name]["test_accuracy"],
            "size": sizes[f"{prefix}_size_bytes"] / 1024,
            "latency": latencies[name]["median_ms"]
        })


# PLOT: ONE PANEL PER MEASUREMENT, ALL BARS START AT ZERO
colors = {"SimpleCNN": "#257de0", "MobileNetV3-Small": "#f47230"}

panels = [
    ("accuracy", "Test accuracy (%)", "higher is better", "{:.2f}%"),
    ("size", "File size (KiB)", "lower is better", "{:,.0f} KiB"),
    ("latency", "Time per image (ms)", "lower is better", "{:.3f} ms")
]

names = [row["name"] for row in rows]
bar_colors = [colors[row["architecture"]] for row in rows]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)

for ax, (key, title, direction, label_format) in zip(axes, panels):
    values = [row[key] for row in rows]
    bars = ax.barh(names, values, height=0.45, color=bar_colors)

    ax.bar_label(
        bars,
        labels=[label_format.format(value) for value in values],
        padding=4,
        color="#191919"
    )

    ax.set_title(f"{title}\n{direction}", loc="left", fontsize=11)
    ax.set_xlim(0, max(values) * 1.35)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")

# First model at the top (the panels share this axis)
axes[0].invert_yaxis()

fig.tight_layout(w_pad=3)
figure_path = figures_dir / "model_trade_offs.png"
fig.savefig(figure_path, dpi=150)
plt.close(fig)


# SUMMARY
print("Figure saved in:", figure_path)
print()
print(f"{'Model':<26}{'Test accuracy':>14}{'Size':>14}{'Median time':>14}")

for row in rows:
    print(
        f"{row['name']:<26}"
        f"{row['accuracy']:>13.2f}%"
        f"{row['size']:>10,.1f} KiB"
        f"{row['latency']:>11.3f} ms"
    )
