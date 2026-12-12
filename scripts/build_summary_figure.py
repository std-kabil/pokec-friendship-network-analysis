"""Rebuild the aggregate Pokec summary figure from the curated result snapshot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
OUTPUT = ROOT / "docs" / "images" / "pokec-mutual-summary.png"


def load_summary() -> dict[str, str]:
    path = RESULTS / "network_summary_mutual.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["Metric"]: row["Value"].replace(",", "") for row in csv.DictReader(stream)}


def number(summary: dict[str, str], key: str) -> float:
    return float(summary[key])


def main(output: Path = OUTPUT) -> None:
    summary = load_summary()
    settings = json.loads((RESULTS / "analysis_settings_mutual.json").read_text(encoding="utf-8"))

    directed_edges = number(summary, "Total Edges (Directed loaded)")
    projected_edges = number(summary, "Total Edges (Undirected derived)")
    mutual_edges = number(summary, "Total Edges (Mutual)")
    all_nodes = number(summary, "Total Nodes (Directed loaded)")
    lcc_nodes = number(summary, "Largest Component Size (nodes)")
    lcc_share = lcc_nodes / all_nodes

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#475569",
        "text.color": "#0f172a",
    })
    fig = plt.figure(figsize=(12, 8), facecolor="#f8fafc")
    fig.set_layout_engine(None)
    grid = fig.add_gridspec(2, 2, height_ratios=(2.2, 1.15), left=0.19, right=0.97,
                            top=0.82, bottom=0.12, hspace=0.56, wspace=0.28)
    ax_edges = fig.add_subplot(grid[0, 0])
    ax_lcc = fig.add_subplot(grid[0, 1])
    ax_metrics = fig.add_subplot(grid[1, :])

    fig.text(0.06, 0.98, "soc-Pokec · reciprocal friendship network", ha="left", va="top", fontsize=20, weight="bold")
    fig.text(0.06, 0.91, "Aggregate snapshot from the SNAP relationship list", color="#64748b", fontsize=11)

    labels = ["Directed input", "Undirected projection", "Reciprocal ties"]
    values = [directed_edges / 1e6, projected_edges / 1e6, mutual_edges / 1e6]
    colors = ["#94a3b8", "#60a5fa", "#0f766e"]
    y = list(range(len(labels)))
    ax_edges.barh(y, values, color=colors, height=0.58)
    ax_edges.set_yticks(y, labels)
    ax_edges.invert_yaxis()
    ax_edges.set_xlim(0, max(values) * 1.24)
    ax_edges.set_xlabel("Edges (millions)")
    ax_edges.set_title("Relationship counts by graph view", loc="left", pad=12)
    ax_edges.grid(axis="x", alpha=0.16)
    ax_edges.set_axisbelow(True)
    for yi, value, count in zip(y, values, [directed_edges, projected_edges, mutual_edges]):
        ax_edges.text(value + max(values) * 0.025, yi, f"{count / 1e6:.2f}M", va="center", color="#334155", weight="bold")
    for spine in ("top", "right", "left"):
        ax_edges.spines[spine].set_visible(False)

    ax_lcc.set_title("Largest component of mutual graph", loc="left", pad=12)
    ax_lcc.barh([0], [lcc_share], color="#0f766e", height=0.48)
    ax_lcc.barh([0], [1 - lcc_share], left=[lcc_share], color="#e2e8f0", height=0.48)
    ax_lcc.set_xlim(0, 1)
    ax_lcc.set_yticks([])
    ax_lcc.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax_lcc.grid(axis="x", alpha=0.16)
    ax_lcc.set_axisbelow(True)
    ax_lcc.text(lcc_share / 2, 0, f"{lcc_share:.1%}\n{lcc_nodes / 1e6:.2f}M nodes", ha="center", va="center", color="white", weight="bold")
    ax_lcc.text(lcc_share + (1 - lcc_share) / 2, 0, f"{(1 - lcc_share):.1%}\noutside LCC", ha="center", va="center", color="#475569")
    ax_lcc.text(0, -0.48, f"{lcc_nodes:,.0f} of {all_nodes:,.0f} nodes", color="#64748b", fontsize=9)
    for spine in ("top", "right", "left"):
        ax_lcc.spines[spine].set_visible(False)

    ax_metrics.axis("off")
    cards = [
        ("Average degree", number(summary, "Average Degree"), "mutual largest component"),
        ("Mean path length", number(summary, "Avg. Degrees of Separation"), f"{settings['shortest_path_pairs']:,} sampled pairs"),
        ("Clustering", number(summary, "Average Clustering Coeff. (sampled)"), f"{settings['clustering_sample_nodes']:,} sampled nodes"),
        ("Louvain modularity", number(summary, "Modularity (sampled)"), f"{settings['community_sample_nodes']:,}-node sample · {number(summary, 'Number of Communities (sampled)'):.0f} communities"),
    ]
    card_positions = (0.02, 0.28, 0.54, 0.79)
    for x, (label, value, note) in zip(card_positions, cards):
        ax_metrics.text(x, 0.78, label, transform=ax_metrics.transAxes, color="#64748b", fontsize=10)
        ax_metrics.text(x, 0.42, f"{value:.4f}" if label in {"Clustering", "Louvain modularity"} else f"{value:.2f}", transform=ax_metrics.transAxes, fontsize=18, weight="bold", color="#0f172a")
        ax_metrics.text(x, 0.14, note, transform=ax_metrics.transAxes, fontsize=8.5, color="#64748b")

    fig.text(0.06, 0.015, "Sampled measures are descriptive; no person or edge identifiers are included.", color="#64748b", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    try:
        shown_path = output.relative_to(ROOT)
    except ValueError:
        shown_path = output
    print(f"Wrote {shown_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination PNG path")
    main(parser.parse_args().output)
