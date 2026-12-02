"""Plot the aggregate ANCOVA contrast; no participant-level input is required."""
from pathlib import Path
import argparse
import csv
import json
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1, "Only the aggregate adjusted contrast is plotted."
    row = rows[0]
    estimate, low, high = [float(row[k]) for k in ("estimate", "ci_low", "ci_high")]
    assert low < estimate < high and int(row["n_cinemas"]) == int(row["n_control"]) == 15
    args.out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plt.subplots(figsize=(88.9 / 25.4, 45 / 25.4))
        fig.subplots_adjust(left=.10, right=.96, bottom=.29, top=.80)
        ax.axvline(0, color="#7A7A7A", linestyle=(0, (3, 3)), linewidth=.8, zorder=1)
        ax.errorbar([estimate], [.40],
                    xerr=[[estimate-low], [high-estimate]], fmt="o",
                    color="#326B8C", ecolor="#326B8C", markersize=5,
                    elinewidth=1.4, capsize=3, zorder=3)
        ax.text(.50, .86, f"{estimate:.3f}  [95% CI {low:.3f}, {high:.3f}]",
                ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set(xlim=(-2, 22), ylim=(0, 1), yticks=[],
               xticks=[0, 5, 10, 15, 20],
               xlabel="Adjusted post-test difference (points)")
        ax.set_title("CineMAS − control", loc="left", fontsize=9, pad=7)
        ax.text(.98, .02, "15 students per group", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="#505050")
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(.6)
        ax.tick_params(axis="x", labelsize=7, width=.6, length=3)
        stem = args.out / "fig6_ancova_adjusted_contrast"
        for suffix in ("svg", "pdf", "png", "tiff"):
            fig.savefig(stem.with_suffix("." + suffix), dpi=600,
                        metadata=({"Creator": "Python Matplotlib", "CreationDate": None, "ModDate": None}
                                  if suffix == "pdf" else {"Date": None} if suffix == "svg" else None))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas = fig.bbox
        for obj in [ax.title, ax.xaxis.label, *ax.texts, *ax.get_xticklabels()]:
            box = obj.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1
            assert box.x1 <= canvas.x1 + 1 and box.y1 <= canvas.y1 + 1, obj.get_text()
        plt.close(fig)
    assert not [w for w in caught if "Glyph" in str(w.message)], caught
    qa = {"backend": "Python", "matplotlib": matplotlib.__version__,
          "size_mm": [88.9, 45], "source_rows": 1, "raw_records": 0,
          "estimate": estimate, "ci": [low, high], "n_per_group": 15,
          "font": font_manager.findfont("Arial"), "text_bounds": "passed",
          "missing_glyph_warnings": 0, "svg_text_editable": True}
    (args.out / "figure_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
