#!/usr/bin/env python3
"""Plot strengthened-oracle success by year on Easy instances only."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from plot_tool_model_success_by_year_232 import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODELS,
    NEW19_RESULT_FILES,
    OLD_RESULT_FILES,
    ROOT,
    TOOLS,
    is_pass,
    load_dataset,
    load_result_map,
    read_jsonl,
)


OUT_DIR = ROOT / "results" / "plots"
DIFFICULTY_FILE = ROOT / "results/rq4_repo_categories/gold_patch_complexity_prod_code_metrics_232.jsonl"
AUGMENTED_ROOTS = (
    ROOT / "results/eval_augmented_alltools_on_14",
    ROOT / "results/eval_augmented_alltools_on_manifest_missing10",
    ROOT / "results/eval_augmented_alltools_on_remaining75_retry2_killed",
    ROOT / "results/eval_augmented_new19_agent_union_killed",
)


def run_key(tool: str, model: str) -> str:
    return f"{tool}_{model}"


def load_easy_ids() -> set[str]:
    easy_ids: set[str] = set()
    for row in read_jsonl(DIFFICULTY_FILE):
        if row.get("difficulty") == "Easy":
            easy_ids.add(str(row["instance_id"]))
    return easy_ids


def load_exposed_ids_by_run() -> dict[str, set[str]]:
    exposed: dict[str, set[str]] = defaultdict(set)
    for root in AUGMENTED_ROOTS:
        if not root.exists():
            continue
        for path in root.glob("*/augmented/results.jsonl"):
            key = path.parts[-3]
            for row in read_jsonl(path):
                if row.get("gold_status") != "pass":
                    continue
                if row.get("verdict") == "killed":
                    exposed[key].add(str(row["instance_id"]))
    return exposed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_ids, year_by_id, _ = load_dataset()
    easy_ids = load_easy_ids()
    easy_dataset_ids = [iid for iid in dataset_ids if iid in easy_ids]
    easy_id_set = set(easy_dataset_ids)
    year_counts: Counter[int] = Counter(year_by_id[iid] for iid in easy_dataset_ids)
    years = sorted(year_counts)
    exposed_by_run = load_exposed_ids_by_run()

    strengthened_by_tool_model_year: dict[tuple[str, str], Counter[int]] = {}
    original_by_tool_model_year: dict[tuple[str, str], Counter[int]] = {}

    for tool in TOOLS:
        for model in MODELS:
            paths = [OLD_RESULT_FILES[(tool, model)], NEW19_RESULT_FILES[(tool, model)]]
            rows_by_id = load_result_map(paths, easy_id_set)
            pass_ids = {iid for iid, row in rows_by_id.items() if is_pass(row)}
            strengthened_ids = pass_ids - exposed_by_run.get(run_key(tool, model), set())
            original_by_tool_model_year[(tool, model)] = Counter(year_by_id[iid] for iid in pass_ids)
            strengthened_by_tool_model_year[(tool, model)] = Counter(
                year_by_id[iid] for iid in strengthened_ids
            )

    model_year_mean: dict[str, dict[str, float]] = defaultdict(dict)
    model_year_original_mean: dict[str, dict[str, float]] = defaultdict(dict)
    for model in MODELS:
        for year in years:
            denom = year_counts[year]
            strengthened_rates = [
                strengthened_by_tool_model_year[(tool, model)].get(year, 0) / denom
                for tool in TOOLS
            ]
            original_rates = [
                original_by_tool_model_year[(tool, model)].get(year, 0) / denom
                for tool in TOOLS
            ]
            model_year_mean[model][str(year)] = sum(strengthened_rates) / len(strengthened_rates)
            model_year_original_mean[model][str(year)] = sum(original_rates) / len(original_rates)

    summary = {
        "denominator": len(easy_dataset_ids),
        "difficulty": "Easy",
        "year_counts": {str(y): year_counts[y] for y in years},
        "definition": (
            "Easy-only strengthened_rate = (normal pass ids - augmented exposed ids) / "
            "Easy instances in that year, averaged across agentless/openhands/mswe"
        ),
        "augmented_roots": [str(p.relative_to(ROOT)) for p in AUGMENTED_ROOTS],
        "model_year_mean_strengthened": model_year_mean,
        "model_year_mean_original": model_year_original_mean,
    }

    json_path = OUT_DIR / "model_success_by_year_tool_mean_232_strengthened_easy_only.json"
    csv_path = OUT_DIR / "model_year_mean_success_232_strengthened_easy_only.csv"
    png_path = OUT_DIR / "model_success_by_year_tool_mean_232_strengthened_easy_only_paper_style_relabel.png"
    pdf_path = png_path.with_suffix(".pdf")

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model",
            "year",
            "easy_instances",
            "tool_mean_strengthened_pass_rate",
            "tool_mean_original_pass_rate",
        ])
        for model in MODELS:
            for year in years:
                writer.writerow([
                    model,
                    year,
                    year_counts[year],
                    f"{model_year_mean[model][str(year)]:.6f}",
                    f"{model_year_original_mean[model][str(year)]:.6f}",
                ])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })
    fig, ax_rate = plt.subplots(figsize=(9.6, 4.8), dpi=220)
    ax_count = ax_rate.twinx()
    ax_count.set_zorder(0)
    ax_rate.set_zorder(1)
    ax_rate.patch.set_alpha(0)

    counts = [year_counts[y] for y in years]
    bars = ax_count.bar(
        years,
        counts,
        width=0.58,
        color="#e5e7eb",
        edgecolor="#d1d5db",
        linewidth=0.6,
        zorder=0,
    )
    for bar, count in zip(bars, counts, strict=True):
        ax_count.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.03,
            str(count),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#64748b",
            zorder=1,
        )
    ax_count.set_ylabel("Instances number", color="#64748b")
    ax_count.tick_params(axis="y", labelcolor="#64748b")
    ax_count.set_ylim(0, max(counts) * 1.4)

    for model in MODELS:
        y_vals = [model_year_mean[model][str(y)] * 100.0 for y in years]
        ax_rate.plot(
            years,
            y_vals,
            marker="o",
            markersize=4.2,
            linewidth=2.0,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            zorder=3,
        )

    ax_rate.set_xlabel("Issue created year")
    ax_rate.set_ylabel("Resolve rate (%)")
    ax_rate.set_xticks(years)
    ax_rate.set_xlim(years[0] - 0.65, years[-1] + 0.65)
    ax_rate.set_ylim(0, 80)
    ax_rate.grid(axis="y", linestyle="--", linewidth=0.6, color="#dbe3ee", alpha=0.9)
    ax_rate.set_axisbelow(True)
    ax_rate.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#e5e7eb",
    )
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {csv_path.relative_to(ROOT)}")
    print(f"Wrote {png_path.relative_to(ROOT)}")
    print(f"Wrote {pdf_path.relative_to(ROOT)}")
    print("easy year_counts:", dict(sorted(year_counts.items())))
    for model in MODELS:
        rates = ", ".join(
            f"{year}:{model_year_mean[model][str(year)] * 100:.2f}%"
            for year in years
        )
        print(f"{model}: {rates}")


if __name__ == "__main__":
    main()
