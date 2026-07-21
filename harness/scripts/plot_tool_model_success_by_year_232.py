#!/usr/bin/env python3
"""Summarize model pass rates by issue year over old 213 + new19.

The 19 new instances do not carry issue creation timestamps in
build_success_new_19.jsonl, so they are assigned to 2025.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OLD_DATASET = ROOT / "build_success.jsonl"
NEW19_DATASET = ROOT / "build_success_new_19.jsonl"
OUT_DIR = ROOT / "results" / "plots"

TOOLS = ("agentless", "openhands", "mswe")
MODELS = ("ds_v32", "ds_v4", "gpt5", "qwen3")
MODEL_LABELS = {
    "ds_v32": "DeepSeek v3.2",
    "ds_v4": "DeepSeek v4 Flash",
    "gpt5": "GPT-5",
    "qwen3": "Qwen3",
}
MODEL_COLORS = {
    "ds_v32": "#2563eb",
    "ds_v4": "#f97316",
    "gpt5": "#16a34a",
    "qwen3": "#9333ea",
}

OLD_RESULT_FILES = {
    ("agentless", "ds_v32"): ROOT / "results/eval_normal_agentless_ds_v32_build_success/normal/results.jsonl",
    ("agentless", "ds_v4"): ROOT / "results/eval_normal_agentless_ds_v4_build_success/normal/results.jsonl",
    ("agentless", "gpt5"): ROOT / "results/eval_normal_agentless_gpt5_build_success/normal/results.jsonl",
    ("agentless", "qwen3"): ROOT / "results/eval_normal_agentless_qwen3_build_success/normal/results.jsonl",
    ("openhands", "ds_v32"): ROOT / "results/eval_normal_openhands_ds_v32_build_success/normal/results.jsonl",
    ("openhands", "ds_v4"): ROOT / "results/eval_normal_openhands_ds_v4_flash_full/normal/results.jsonl",
    ("openhands", "gpt5"): ROOT / "results/eval_normal_openhands_gpt5_build_success/normal/results.jsonl",
    ("openhands", "qwen3"): ROOT / "results/eval_normal_openhands_qwen3_build_success/normal/results.jsonl",
    ("mswe", "ds_v32"): ROOT / "results/eval_normal_mswe_dsv32_full/normal/results.jsonl",
    ("mswe", "ds_v4"): ROOT / "results/eval_normal_mswe_ds_v4_flash_full/normal/results.jsonl",
    ("mswe", "gpt5"): ROOT / "results/eval_normal_mswe_gpt-5_full/normal/results.jsonl",
    ("mswe", "qwen3"): ROOT / "results/eval_normal_mswe_qwen3_full/normal/results.jsonl",
}

NEW19_RESULT_FILES = {
    ("agentless", "ds_v32"): ROOT / "results/eval_normal_new19_agentless/agentless_deepseek-v3.2_new19_patch/normal/results.jsonl",
    ("agentless", "ds_v4"): ROOT / "results/eval_normal_new19_agentless/agentless_deepseek-v4-flash_new19_patch/normal/results.jsonl",
    ("agentless", "gpt5"): ROOT / "results/eval_normal_new19_agentless/agentless_gpt5_2025_0807_new19_patch/normal/results.jsonl",
    ("agentless", "qwen3"): ROOT / "results/eval_normal_new19_agentless/agentless_qwen3_coder_480b_a35b_instruct_new19_patch/normal/results.jsonl",
    ("openhands", "ds_v32"): ROOT / "results/eval_normal_new19/openhands_deepseek-v3.2-exp_19new_patch/normal/results.jsonl",
    ("openhands", "ds_v4"): ROOT / "results/eval_normal_new19/openhands_deepseek-v4-flash_19new_patch/normal/results.jsonl",
    ("openhands", "gpt5"): ROOT / "results/eval_normal_new19/openhands_gpt-5_19new_patch/normal/results.jsonl",
    ("openhands", "qwen3"): ROOT / "results/eval_normal_new19/openhands_qwen3-coder_19new_patch/normal/results.jsonl",
    ("mswe", "ds_v32"): ROOT / "results/eval_normal_new19/sweagent_ds-v3.2_19new_patch/normal/results.jsonl",
    ("mswe", "ds_v4"): ROOT / "results/eval_normal_new19/sweagent_ds-v4-flash_19new_patch/normal/results.jsonl",
    ("mswe", "gpt5"): ROOT / "results/eval_normal_new19/sweagent_gpt-5_19new_patch/normal/results.jsonl",
    ("mswe", "qwen3"): ROOT / "results/eval_normal_new19/sweagent_qwen3-coder_19new_patch/normal/results.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_pass(row: dict[str, Any]) -> bool:
    return row.get("verdict") == "pass" or row.get("status") == "pass"


def load_dataset() -> tuple[list[str], dict[str, int], Counter[int]]:
    ids: list[str] = []
    year_by_id: dict[str, int] = {}
    year_counts: Counter[int] = Counter()

    for row in read_jsonl(OLD_DATASET):
        iid = str(row["instance_id"])
        year = int(str(row["created_at"])[:4])
        ids.append(iid)
        year_by_id[iid] = year
        year_counts[year] += 1

    for row in read_jsonl(NEW19_DATASET):
        iid = str(row["instance_id"])
        year = 2025
        ids.append(iid)
        year_by_id[iid] = year
        year_counts[year] += 1

    if len(ids) != len(set(ids)):
        raise ValueError("old and new19 datasets contain duplicate instance_id values")
    return ids, year_by_id, year_counts


def load_result_map(paths: list[Path], dataset_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows_by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            iid = str(row.get("instance_id") or "")
            if iid in dataset_ids:
                rows_by_id[iid] = row
    return rows_by_id


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_ids, year_by_id, year_counts = load_dataset()
    dataset_id_set = set(dataset_ids)
    years = sorted(year_counts)
    denominator = len(dataset_ids)

    series: dict[str, dict[str, Any]] = {}
    pass_by_tool_model_year: dict[tuple[str, str], Counter[int]] = {}

    for tool in TOOLS:
        for model in MODELS:
            paths = [OLD_RESULT_FILES[(tool, model)], NEW19_RESULT_FILES[(tool, model)]]
            rows_by_id = load_result_map(paths, dataset_id_set)
            pass_ids = {iid for iid, row in rows_by_id.items() if is_pass(row)}
            pass_years: Counter[int] = Counter(year_by_id[iid] for iid in pass_ids)
            pass_by_tool_model_year[(tool, model)] = pass_years
            series[f"{tool}/{model}"] = {
                "result_files": [str(path.relative_to(ROOT)) for path in paths],
                "denominator": denominator,
                "evaluated": len(rows_by_id),
                "missing": denominator - len(rows_by_id),
                "pass": len(pass_ids),
                "pass_rate": len(pass_ids) / denominator,
                "pass_by_year": {str(y): pass_years.get(y, 0) for y in years},
                "rate_by_year": {
                    str(y): pass_years.get(y, 0) / year_counts[y] for y in years
                },
            }

    model_year_mean: dict[str, dict[str, float]] = defaultdict(dict)
    for model in MODELS:
        for year in years:
            rates = [
                pass_by_tool_model_year[(tool, model)].get(year, 0) / year_counts[year]
                for tool in TOOLS
            ]
            model_year_mean[model][str(year)] = sum(rates) / len(rates)

    summary = {
        "denominator": denominator,
        "old_denominator": 213,
        "new19_denominator": 19,
        "new19_assigned_year": 2025,
        "year_counts": {str(y): year_counts[y] for y in years},
        "tools": list(TOOLS),
        "models": list(MODELS),
        "series": series,
        "model_year_mean": model_year_mean,
        "definition": {
            "pass": "verdict == 'pass' or status == 'pass'",
            "denominator": "old 213 build_success instances plus new19; missing eval rows count as non-pass",
            "new19_year": "all 19 new instances assigned to 2025 by user instruction",
            "model_year_mean": "arithmetic mean of agentless, openhands, and mswe pass rates for the model in that year",
        },
    }

    json_path = OUT_DIR / "tool_model_success_by_year_232.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = OUT_DIR / "model_year_mean_success_232.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "year", "year_instances", "tool_mean_pass_rate"])
        for model in MODELS:
            for year in years:
                writer.writerow([
                    model,
                    year,
                    year_counts[year],
                    f"{model_year_mean[model][str(year)]:.6f}",
                ])

    plot_path = OUT_DIR / "model_success_by_year_tool_mean_232.png"
    fig, ax_rate = plt.subplots(figsize=(13.5, 7.2), dpi=180)
    ax_count = ax_rate.twinx()
    ax_count.set_zorder(0)
    ax_rate.set_zorder(1)
    ax_rate.patch.set_alpha(0)

    counts = [year_counts[y] for y in years]
    bars = ax_count.bar(
        years,
        counts,
        width=0.62,
        color="#e5e7eb",
        edgecolor="#cbd5e1",
        linewidth=0.8,
        zorder=0,
    )
    for bar, count in zip(bars, counts, strict=True):
        ax_count.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.025,
            str(count),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
            zorder=1,
        )
    ax_count.set_ylabel("instances", color="#64748b", fontsize=10)
    ax_count.tick_params(axis="y", labelcolor="#64748b")
    ax_count.set_ylim(0, max(counts) * 1.35)

    for model in MODELS:
        y_vals = [model_year_mean[model][str(y)] * 100.0 for y in years]
        ax_rate.plot(
            years,
            y_vals,
            marker="o",
            markersize=5.5,
            linewidth=2.4,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            zorder=3,
        )

    ax_rate.set_title("Model success rate by issue year", fontsize=16, weight="bold", pad=14)
    ax_rate.set_xlabel("Issue created year", fontsize=11)
    ax_rate.set_ylabel("Pass rate, averaged across 3 tools (%)", fontsize=11)
    ax_rate.set_xticks(years)
    ax_rate.set_xlim(years[0] - 0.7, years[-1] + 0.7)
    ax_rate.set_ylim(0, 60)
    ax_rate.grid(axis="y", linestyle="--", linewidth=0.7, color="#cbd5e1", alpha=0.75)
    ax_rate.set_axisbelow(True)
    ax_rate.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#e5e7eb",
        fontsize=10,
    )
    ax_rate.text(
        0.01,
        -0.16,
        "2025 includes the 19 new instances. Denominator is instances in that year; missing eval rows count as non-pass. "
        "Each model line is the mean of agentless, openhands, and mswe.",
        transform=ax_rate.transAxes,
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {csv_path.relative_to(ROOT)}")
    print(f"Wrote {plot_path.relative_to(ROOT)}")
    print("year_counts:", dict(sorted(year_counts.items())))
    for model in MODELS:
        rates = ", ".join(
            f"{year}:{model_year_mean[model][str(year)] * 100:.2f}%"
            for year in years
        )
        print(f"{model}: {rates}")


if __name__ == "__main__":
    main()
