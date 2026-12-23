"""scripts/verity_plot_helpers.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Shared publication-quality Matplotlib styling, Okabe-Ito colorblind-safe
palette, multi-format exporter (PNG 300/600 DPI + PDF + SVG), and catalog tracker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "B1": "#0072B2",  # Blue
    "B2": "#E69F00",  # Orange
    "B3": "#009E73",  # Bluish green
    "B4": "#56B4E9",  # Sky blue
    "B5": "#CC79A7",  # Reddish purple
    "B6": "#D55E00",  # Vermilion
    "B7": "#000000",  # Black (Proposed Verity AI)
    "DEV": "#0072B2",
    "TEST": "#D55E00",
}

SHORT_LABELS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
VERDICT_SHORT = ["SUP", "CON", "PART", "INSUFF", "CONF", "TEMP"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


class FigureCatalog:
    def __init__(self, master_root: Path) -> None:
        self.master_root = master_root
        self.entries: list[dict[str, Any]] = []

    def save_fig(
        self,
        fig: plt.Figure,
        rel_dir: str,
        filename_stem: str,
        fig_id: str,
        title: str,
        split: str,
        metric_def: str,
        source_artifact: str,
        source_data_file: str,
        caption: str,
        sample_size: str,
        limitations: str,
        dpi: int = 300,
    ) -> dict[str, str]:
        out_dir = self.master_root / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / f"{filename_stem}.png"
        pdf_path = out_dir / f"{filename_stem}.pdf"
        svg_path = out_dir / f"{filename_stem}.svg"

        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(svg_path, bbox_inches="tight")
        plt.close(fig)

        entry = {
            "figure_id": fig_id,
            "title": title,
            "split": split,
            "metric_definition": metric_def,
            "source_artifact": source_artifact,
            "source_data_file": source_data_file,
            "png_path": str(png_path.relative_to(self.master_root)),
            "pdf_path": str(pdf_path.relative_to(self.master_root)),
            "svg_path": str(svg_path.relative_to(self.master_root)),
            "generation_script": "scripts/generate_verity_research_package.py",
            "caption": caption,
            "sample_size": sample_size,
            "limitations": limitations,
            "verification_status": "VERIFIED_PNG_PDF_SVG",
        }
        self.entries.append(entry)
        return entry
