"""Charts for the precision comparison.

Reads results/benchmark.json (never re-runs the benchmark, never invents a
number) and writes PNGs into results/.

Colors are a validated categorical palette -- fixed order, one hue per
precision, never cycled. Every mark is also direct-labeled, so identity is
never carried by color alone.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical slots (light surface). Assigned in fixed order.
PALETTE = {
    "FP32": "#2a78d6",          # blue
    "FP16": "#eb6834",          # orange
    "INT8-dynamic": "#1baf7a",  # aqua
    "INT8-static": "#4a3aa7",   # violet
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e3e2dd"

ORDER = ["FP32", "FP16", "INT8-dynamic", "INT8-static"]


def style_axes(ax, ylabel: str, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, fontweight="600", loc="left", pad=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def bar_panel(ax, names, values, ylabel, title, fmt="{:.2f}"):
    colors = [PALETTE[n] for n in names]
    bars = ax.bar(range(len(names)), values, color=colors, width=0.62)
    for b in bars:
        b.set_linewidth(2)
        b.set_edgecolor(SURFACE)  # 2px surface gap between adjacent fills
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("-", "-\n") for n in names], fontsize=8)
    top = max(values) if values else 1
    for i, v in enumerate(values):
        ax.text(
            i, v + top * 0.03, fmt.format(v),
            ha="center", va="bottom", fontsize=9, color=INK, fontweight="600",
        )
    ax.set_ylim(0, top * 1.20)
    style_axes(ax, ylabel, title)


def main(path: str = "results/benchmark.json") -> None:
    with open(path) as f:
        payload = json.load(f)
    res = payload["results"]
    hw = payload["hardware"]
    names = [n for n in ORDER if n in res]

    # ---------- Figure 1: four-panel comparison (small multiples, one axis each)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    fig.patch.set_facecolor(SURFACE)

    bar_panel(
        axes[0], names, [res[n]["size_mb"] for n in names],
        "MB", "Model size on disk", "{:.2f}",
    )

    for ax, bs in zip(axes[1:3], (1, 32)):
        avail = [n for n in names if "p50_ms" in res[n]["latency"].get(f"bs{bs}", {})]
        bar_panel(
            ax, avail, [res[n]["latency"][f"bs{bs}"]["p50_ms"] for n in avail],
            "ms", f"CPU latency p50 — batch {bs}", "{:.2f}",
        )
        missing = [n for n in names if n not in avail]
        if missing:
            ax.text(
                0.5, 0.94, f"not runnable on CPU: {', '.join(missing)}",
                transform=ax.transAxes, ha="center", fontsize=7.5,
                color=INK_2, style="italic",
            )

    accs = [n for n in names if res[n]["accuracy_pct"] == res[n]["accuracy_pct"]]
    bar_panel(
        axes[3], accs, [res[n]["accuracy_pct"] for n in accs],
        "%", "Top-1 accuracy — CIFAR-10 test", "{:.2f}",
    )
    axes[3].set_ylim(0, 100)

    fig.suptitle(
        f"ResNet18 / CIFAR-10 precision comparison — {hw['cpu']}, "
        f"{hw['torch_threads']} torch threads, {hw['quantized_engine']} backend",
        color=INK_2, fontsize=9.5, y=1.0,
    )
    fig.tight_layout()
    fig.savefig("results/precision_comparison.png", dpi=160, facecolor=SURFACE)
    print("[plot] wrote results/precision_comparison.png")

    # ---------- Figure 2: the tradeoff itself (latency vs accuracy)
    fig2, ax = plt.subplots(figsize=(7.2, 5.2))
    fig2.patch.set_facecolor(SURFACE)
    plotted = [
        n for n in names
        if "p50_ms" in res[n]["latency"].get("bs1", {})
        and res[n]["accuracy_pct"] == res[n]["accuracy_pct"]
    ]
    for n in plotted:
        x = res[n]["latency"]["bs1"]["p50_ms"]
        y = res[n]["accuracy_pct"]
        ax.scatter(
            x, y, s=190, color=PALETTE[n], zorder=3,
            edgecolors=SURFACE, linewidths=2,  # 2px surface ring
        )
        ax.annotate(
            f"{n}\n{x:.2f} ms · {y:.2f}%",
            (x, y), textcoords="offset points", xytext=(0, 16),
            ha="center", fontsize=9, color=INK,
        )
    style_axes(ax, "Top-1 accuracy (%)", "Latency / accuracy tradeoff — batch size 1, CPU")
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.set_xlabel("Latency p50 (ms, lower is better)", color=INK_2, fontsize=9)

    ys = [res[n]["accuracy_pct"] for n in plotted]
    xs = [res[n]["latency"]["bs1"]["p50_ms"] for n in plotted]
    pad_y = max(0.6, (max(ys) - min(ys)) * 0.55)
    pad_x = max(xs) * 0.16
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y * 1.6)
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    fig2.tight_layout()
    fig2.savefig("results/latency_accuracy_tradeoff.png", dpi=160, facecolor=SURFACE)
    print("[plot] wrote results/latency_accuracy_tradeoff.png")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
