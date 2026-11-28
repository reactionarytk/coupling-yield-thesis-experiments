# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from common import (
    CANDIDATE_CONFIGS,
    RESULTS,
    SOURCE_PATHS,
    align_endpoint_pair,
    build_technical_profiles,
    candidate_selection_key,
    canonical_rdchiral_smarts,
    dump_json,
    evaluate_templates,
    grouped_split,
    induce,
    jaccard,
    load_records,
    prototype_jaccard,
    ratio,
    subset_records,
    wilson_interval,
    write_csv,
)


SEEDS = {"Heck": 20260824, "Suzuki": 20260825}
FAMILIES = ["Heck", "Suzuki"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-run Heck and Suzuki family-conditioned parent induction without family chemistry gates."
    )
    parser.add_argument("--quick", action="store_true", help="Use three stability repeats.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    return parser.parse_args()


def split_summary(
    records: list[dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    train_indices: set[int],
    test_indices: set[int],
    train_groups: set[str],
    test_groups: set[str],
) -> dict[str, Any]:
    train_role0 = {
        str(profiles[index].get("canonical_role0_scaffold_key"))
        for index in train_indices
        if profiles[index].get("canonical_role0_scaffold_key")
    }
    test_role0 = {
        str(profiles[index].get("canonical_role0_scaffold_key"))
        for index in test_indices
        if profiles[index].get("canonical_role0_scaffold_key")
    }
    return {
        "all_technical_success_records": len(records),
        "train_records": len(train_indices),
        "test_records": len(test_indices),
        "train_group_count": len(train_groups),
        "test_group_count": len(test_groups),
        "group_overlap": len(train_groups & test_groups),
        "canonical_role0_scaffold_overlap": len(train_role0 & test_role0),
        "single_form_records": sum(bool(row.get("single_form")) for row in profiles.values()),
        "technical_residual_records": sum(not bool(row.get("single_form")) for row in profiles.values()),
    }


def select_candidate(
    family: str,
    fit_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    profiles_by_index: dict[int, dict[str, Any]],
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    fit_induction = induce(fit_records)
    rows: list[dict[str, Any]] = []
    for name, candidate in fit_induction["candidates"].items():
        metrics, _predictions = evaluate_templates(
            validation_records,
            [str(candidate["smarts"])],
            family,
            fit_induction["role_model"],
            str(fit_induction["main_signature"]),
            profiles_by_index,
            f"internal_validation_{name}",
        )
        rows.append(
            {
                "candidate": name,
                "smarts": candidate["smarts"],
                "broadness_risk": candidate["broadness_risk"],
                "evidence_retention": candidate["evidence_retention"],
                "strict_rate_all": metrics["strict_rate_all"],
                "role_rate_all": metrics["role_rate_all"],
                "match_rate_all": metrics["match_rate_all"],
                "selection_key": candidate_selection_key(metrics, candidate),
                "metrics": metrics,
            }
        )
    best_rate_row = max(rows, key=lambda row: float(row["strict_rate_all"]))
    best_success = int(best_rate_row["metrics"]["strict_success"])
    best_total = int(best_rate_row["metrics"]["all_technical_success_total"])
    best_lower, _best_upper = wilson_interval(best_success, best_total)
    statistically_competitive = [
        row
        for row in rows
        if float(row["metrics"]["wilson_95_all"][1]) >= best_lower
    ]
    selected = max(
        statistically_competitive,
        key=lambda row: (
            int(row["evidence_retention"]),
            float(row["strict_rate_all"]),
            float(row["role_rate_all"]),
            -float(row["broadness_risk"]),
        ),
    )
    for row in rows:
        row["best_rate_wilson_lower"] = best_lower
        row["statistically_competitive"] = row in statistically_competitive
    return str(selected["candidate"]), fit_induction, rows


def exact_identity_coverage(test: list[dict[str, Any]], exact_library: list[str]) -> dict[str, Any]:
    library = set(exact_library)
    hits = sum(canonical_rdchiral_smarts(record) in library for record in test)
    return {"hits": hits, "total": len(test), "rate": ratio(hits, len(test))}


def sample_training_records(
    train: list[dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for record in train:
        index = int(record["index"])
        key = profiles[index].get("canonical_role0_scaffold_key") or f"technical-residual:{index}"
        groups[str(key)].append(index)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    selected_count = max(1, int(math.ceil(len(keys) * fraction)))
    selected_indices = {index for key in keys[:selected_count] for index in groups[key]}
    return subset_records(train, selected_indices)


def run_stability(
    family: str,
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    full_induction: dict[str, Any],
    selected_name: str,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    reference_smarts = str(full_induction["candidates"][selected_name]["smarts"])
    reference_metrics, _ = evaluate_templates(
        test,
        [reference_smarts],
        family,
        full_induction["role_model"],
        str(full_induction["main_signature"]),
        profiles,
        "stability_reference",
    )
    fractions: dict[str, Any] = {}
    for fraction in (0.50, 0.75):
        runs: list[dict[str, Any]] = []
        for repeat in range(repeats):
            sampled = sample_training_records(train, profiles, fraction, seed + repeat * 101)
            induction = induce(sampled)
            candidate = induction["candidates"][selected_name]
            metrics, _rows = evaluate_templates(
                test,
                [str(candidate["smarts"])],
                family,
                induction["role_model"],
                str(induction["main_signature"]),
                profiles,
                f"stability_{fraction:.2f}_{repeat:02d}",
            )
            runs.append(
                {
                    "repeat": repeat,
                    "sample_records": len(sampled),
                    "parent_smarts": candidate["smarts"],
                    "same_parent": str(candidate["smarts"]) == reference_smarts,
                    "main_signature_same": induction["main_signature"] == full_induction["main_signature"],
                    "prototype_jaccard": prototype_jaccard(
                        induction["role_model"], full_induction["role_model"]
                    ),
                    "strict_rate_all": metrics["strict_rate_all"],
                    "success_jaccard": jaccard(
                        metrics["strict_success_indices"], reference_metrics["strict_success_indices"]
                    ),
                }
            )
        fractions[f"{fraction:.2f}"] = {
            "runs": runs,
            "identical_parent_frequency": sum(bool(row["same_parent"]) for row in runs),
            "main_signature_frequency": sum(bool(row["main_signature_same"]) for row in runs),
            "prototype_jaccard_mean": round(
                sum(float(row["prototype_jaccard"]) for row in runs) / max(1, len(runs)), 6
            ),
            "strict_rate_mean": round(
                sum(float(row["strict_rate_all"]) for row in runs) / max(1, len(runs)), 6
            ),
            "strict_rate_min": min(float(row["strict_rate_all"]) for row in runs),
            "strict_rate_max": max(float(row["strict_rate_all"]) for row in runs),
            "success_jaccard_mean": round(
                sum(float(row["success_jaccard"]) for row in runs) / max(1, len(runs)), 6
            ),
        }
    return {
        "reference_parent": reference_smarts,
        "reference_metrics": reference_metrics,
        "sampling_unit": "canonical endpoint-0 scaffold groups; no family chemistry rule",
        "repeats": repeats,
        "fractions": fractions,
    }


def feature_sample(
    family: str,
    records: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    role_model: dict[str, Any],
    count: int = 30,
) -> list[dict[str, Any]]:
    records_by_index = {int(record["index"]): record for record in records}
    selected = [row for row in prediction_rows if row["strict_success"]][:count]
    result: list[dict[str, Any]] = []
    for row in selected:
        index = int(row["index"])
        profile = profiles[index]
        endpoints, margin, ambiguous = align_endpoint_pair(
            list(profile["canonical_endpoints"]), role_model
        )
        record = records_by_index[index]
        result.append(
            {
                "family": family,
                "index": index,
                "reaction": record.get("reaction"),
                "mapped_reaction": record.get("mapped_reaction"),
                "Core_A_1_map": endpoints[0]["map"],
                "Core_B_1_map": endpoints[1]["map"],
                "Core_A_1_component": endpoints[0]["component"],
                "Core_B_1_component": endpoints[1]["component"],
                "Core_A_1_component_index": endpoints[0]["component_index"],
                "Core_B_1_component_index": endpoints[1]["component_index"],
                "role_alignment_margin": margin,
                "role_alignment_ambiguous": ambiguous,
            }
        )
    return result


def run_family(
    family: str,
    output_root: Path,
    repeats: int,
) -> dict[str, Any]:
    print(f"[{family}] loading source evidence", flush=True)
    report, records = load_records(family)
    profiles_list = build_technical_profiles(records)
    profiles = {int(row["index"]): row for row in profiles_list}
    seed = SEEDS[family]
    train_indices, test_indices, train_groups, test_groups = grouped_split(
        records, profiles, 0.20, seed
    )
    train = subset_records(records, train_indices)
    test = subset_records(records, test_indices)
    fit_indices, validation_indices, _fit_groups, _validation_groups = grouped_split(
        train, profiles, 0.20, seed + 1
    )
    fit_records = subset_records(train, fit_indices)
    validation_records = subset_records(train, validation_indices)
    print(
        f"[{family}] outer train/test={len(train)}/{len(test)}; "
        f"inner fit/validation={len(fit_records)}/{len(validation_records)}",
        flush=True,
    )
    selected_name, fit_induction, validation_rows = select_candidate(
        family, fit_records, validation_records, profiles
    )
    print(f"[{family}] selected candidate={selected_name}", flush=True)
    induction = induce(train)
    selected = induction["candidates"][selected_name]
    parent_metrics, parent_predictions = evaluate_templates(
        test,
        [str(selected["smarts"])],
        family,
        induction["role_model"],
        str(induction["main_signature"]),
        profiles,
        "selected_parent_frozen_test",
    )
    exact_library = sorted(
        {canonical_rdchiral_smarts(record) for record in train if canonical_rdchiral_smarts(record)}
    )
    exact_metrics, exact_predictions = evaluate_templates(
        test,
        exact_library,
        family,
        induction["role_model"],
        str(induction["main_signature"]),
        profiles,
        "train_exact_rdchiral_library_frozen_test",
    )
    ablations: dict[str, Any] = {}
    for name, candidate in induction["candidates"].items():
        metrics, _ = evaluate_templates(
            test,
            [str(candidate["smarts"])],
            family,
            induction["role_model"],
            str(induction["main_signature"]),
            profiles,
            f"ablation_{name}",
        )
        ablations[name] = {"candidate": candidate, "metrics": metrics}
    atom_map_metrics, atom_map_predictions = evaluate_templates(
        test,
        [str(induction["atom_map_parent"]["smarts"])],
        family,
        induction["role_model"],
        str(induction["main_signature"]),
        profiles,
        "ablation_atom_map_sorted_parent",
    )
    ablations["atom_map_sort"] = {
        "candidate": induction["atom_map_parent"],
        "metrics": atom_map_metrics,
    }
    print(
        f"[{family}] parent={parent_metrics['strict_success']}/{parent_metrics['all_technical_success_total']} "
        f"exact-center={exact_metrics['center_correct']}/{exact_metrics['all_technical_success_total']}",
        flush=True,
    )
    stability = run_stability(
        family, train, test, profiles, induction, selected_name, repeats, seed + 1000
    )
    samples = feature_sample(
        family, test, parent_predictions, profiles, induction["role_model"], count=30
    )
    family_dir = output_root / family.lower()
    family_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        family_dir / "split_assignments.csv",
        [
            {
                "index": int(record["index"]),
                "split": "train" if int(record["index"]) in train_indices else "test",
                "canonical_role0_scaffold_key": profiles[int(record["index"])].get(
                    "canonical_role0_scaffold_key"
                ),
                "single_form": profiles[int(record["index"])].get("single_form"),
                "technical_reason": profiles[int(record["index"])].get("reason"),
            }
            for record in records
        ],
    )
    write_csv(family_dir / "parent_test_predictions.csv", parent_predictions)
    write_csv(family_dir / "exact_library_test_predictions.csv", exact_predictions)
    write_csv(family_dir / "atom_map_ablation_predictions.csv", atom_map_predictions)
    write_csv(family_dir / "feature_interface_30.csv", samples)
    write_csv(
        family_dir / "validation_candidate_scores.csv",
        [{key: value for key, value in row.items() if key != "metrics"} for row in validation_rows],
    )
    dump_json(
        family_dir / "parent_template_package.json",
        {
            "name": f"{family}_Family_Conditioned_RDChiral_Parent_v2",
            "family": family,
            "reaction_smarts": [selected["smarts"]],
            "roles": ["Core_A_1", "Core_B_1", "P_Core_A_1", "P_Core_B_1"],
            "role_groups": {
                "Core_A_1": "FragmentA_ReactionCenter",
                "Core_B_1": "FragmentB_ReactionCenter",
                "P_Core_A_1": "P",
                "P_Core_B_1": "P",
            },
            "family_chemistry_rules_used": False,
            "selection": {
                "candidate": selected_name,
                "inner_validation_only": True,
                "test_used_for_selection": False,
            },
            "learned_evidence": induction,
        },
    )
    summary = {
        "family": family,
        "source_path": SOURCE_PATHS[family],
        "source_report_records": len(report.get("records", [])),
        "method": "same-family dataset conditioned; no family-specific chemistry gate",
        "split": split_summary(
            records, profiles, train_indices, test_indices, train_groups, test_groups
        ),
        "inner_selection": {
            "fit_records": len(fit_records),
            "validation_records": len(validation_records),
            "selected_candidate": selected_name,
            "candidate_scores": validation_rows,
            "fit_induction_main_signature": fit_induction["main_signature"],
        },
        "induction": induction,
        "selected_parent": selected,
        "parent_test_metrics": parent_metrics,
        "exact_template_count": len(exact_library),
        "exact_identity_coverage": exact_identity_coverage(test, exact_library),
        "exact_library_test_metrics": exact_metrics,
        "compression_ratio": len(exact_library),
        "ablations": ablations,
        "stability": stability,
        "feature_interface_sample_count": len(samples),
    }
    dump_json(family_dir / "summary.json", summary)
    return summary


def cross_family_boundary(
    summaries: dict[str, dict[str, Any]], output_root: Path
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for source_family, negative_family in (("Heck", "Suzuki"), ("Suzuki", "Heck")):
        _report, negative_records = load_records(negative_family)
        negative_profiles = {
            int(row["index"]): row for row in build_technical_profiles(negative_records)
        }
        source = summaries[source_family]
        metrics, rows = evaluate_templates(
            negative_records,
            [str(source["selected_parent"]["smarts"])],
            source_family,
            source["induction"]["role_model"],
            str(source["induction"]["main_signature"]),
            negative_profiles,
            f"{source_family}_parent_on_{negative_family}_frozen_negative",
        )
        key = f"{source_family}_on_{negative_family}"
        result[key] = metrics
        write_csv(output_root / f"boundary_{key.lower()}.csv", rows)
    return result


def create_figures(summaries: dict[str, dict[str, Any]], boundary: dict[str, Any], output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    colors = {"Heck": "#1D3F66", "Suzuki": "#F28E2B"}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    x = [0, 1]
    width = 0.24
    all_counts = [summaries[f]["split"]["all_technical_success_records"] for f in FAMILIES]
    main_counts = [summaries[f]["induction"]["main_weight"] for f in FAMILIES]
    test_counts = [summaries[f]["split"]["test_records"] for f in FAMILIES]
    for offset, values, label, color in (
        (-width, all_counts, "All technical successes", "#C9D3DE"),
        (0.0, main_counts, "Train learned-main support", "#76B7B2"),
        (width, test_counts, "Frozen test", "#4E79A7"),
    ):
        bars = axes[0].bar([value + offset for value in x], values, width, label=label, color=color)
        axes[0].bar_label(bars, fontsize=8, padding=2)
    axes[0].set_xticks(x, FAMILIES)
    axes[0].set_ylabel("Number of records")
    axes[0].set_title("a  Full technical-success denominator audit", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)

    parent_rates = [100 * summaries[f]["parent_test_metrics"]["strict_rate_all"] for f in FAMILIES]
    exact_rates = [100 * summaries[f]["exact_library_test_metrics"]["center_rate_all"] for f in FAMILIES]
    bars1 = axes[1].bar([value - width / 2 for value in x], exact_rates, width, color="#8F8F8F", label="Exact library center")
    bars2 = axes[1].bar([value + width / 2 for value in x], parent_rates, width, color=[colors[f] for f in FAMILIES], label="Parent strict roles")
    axes[1].bar_label(bars1, fmt="%.2f%%", fontsize=8, padding=2)
    axes[1].bar_label(bars2, fmt="%.2f%%", fontsize=8, padding=2)
    axes[1].set_xticks(x, FAMILIES)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Frozen-test rate (%)")
    axes[1].set_title("b  Full-denominator generalization", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_no_gate_generalization.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))
    for family, offset in (("Heck", -0.18), ("Suzuki", 0.18)):
        values = [
            100 * summaries[family]["parent_test_metrics"]["role_rate_all"],
            100 * summaries[family]["ablations"]["atom_map_sort"]["metrics"]["role_rate_all"],
            100 * summaries[family]["ablations"]["center_only"]["metrics"]["role_rate_all"],
        ]
        bars = axes[0].bar(
            [i + offset for i in range(3)], values, 0.34, label=family, color=colors[family]
        )
        axes[0].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    axes[0].set_xticks(range(3), ["Learned roles", "Atom-map", "Center-only"], rotation=12)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Role-complete rate (%)")
    axes[0].set_title("a  Role-alignment ablation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)

    for family in FAMILIES:
        means = [
            100 * summaries[family]["stability"]["fractions"][key]["strict_rate_mean"]
            for key in ("0.50", "0.75")
        ] + [100 * summaries[family]["parent_test_metrics"]["strict_rate_all"]]
        axes[1].plot([50, 75, 100], means, marker="o", linewidth=2, label=family, color=colors[family])
    axes[1].set_ylim(80, 101)
    axes[1].set_xticks([50, 75, 100])
    axes[1].set_xlabel("Training scaffold groups (%)")
    axes[1].set_ylabel("Strict frozen-test rate (%)")
    axes[1].set_title("b  Sample stability", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8)

    boundary_values = [
        100 * boundary["Heck_on_Suzuki"]["match_rate_all"],
        100 * boundary["Suzuki_on_Heck"]["match_rate_all"],
    ]
    bars = axes[2].bar([0, 1], boundary_values, color=[colors["Heck"], colors["Suzuki"]])
    axes[2].bar_label(bars, fmt="%.2f%%", fontsize=8, padding=2)
    axes[2].set_xticks([0, 1], ["Heck parent\non Suzuki", "Suzuki parent\non Heck"])
    axes[2].set_ylim(0, max(5, max(boundary_values) * 1.25 + 0.5))
    axes[2].set_ylabel("Cross-family raw match (%)")
    axes[2].set_title("c  Boundary control", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output / "fig_roles_stability_boundary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_interpretation(summaries: dict[str, dict[str, Any]], boundary: dict[str, Any], output: Path) -> None:
    lines = [
        "# 无家族化学门控父模板实验结果",
        "",
        "本实验把 Heck 与 Suzuki 作为化工人员已经确认的两个同家族数据集分别输入。家族名称只保留为元数据；归纳代码没有读取卤素、B、C=C 或 N 等家族化学规则。",
        "",
    ]
    for family in FAMILIES:
        item = summaries[family]
        metrics = item["parent_test_metrics"]
        lines.extend(
            [
                f"## {family}",
                "",
                f"- 全部技术成功记录：{item['split']['all_technical_success_records']}；训练/测试：{item['split']['train_records']}/{item['split']['test_records']}。",
                f"- 训练集自动学习的主事件：`{item['induction']['main_signature']}`，训练支持率 {100*item['induction']['main_support_rate']:.2f}%。",
                f"- 内部验证自动选择：`{item['inner_selection']['selected_candidate']}`。",
                f"- 父模板：`{item['selected_parent']['smarts']}`。",
                f"- 冻结测试严格成功：{metrics['strict_success']}/{metrics['all_technical_success_total']}（{100*metrics['strict_rate_all']:.2f}%）；分母未使用家族化学门控。",
                f"- 训练精确模板数：{item['exact_template_count']}，压缩为 1 个父模板。",
                "",
            ]
        )
    lines.extend(
        [
            "## 边界",
            "",
            f"- Heck 父模板在 Suzuki 冻结来源上的原始匹配率：{100*boundary['Heck_on_Suzuki']['match_rate_all']:.2f}%。",
            f"- Suzuki 父模板在 Heck 冻结来源上的原始匹配率：{100*boundary['Suzuki_on_Heck']['match_rate_all']:.2f}%。",
            "- 主事件外记录和 RDChiral 不可解析组均保留为残差；它们不在评价前删除。",
            "- 自动角色轨道是数据接口约定，不替代人工化学命名；xTB/DFT 只要求同一轨道在全数据内稳定。",
        ]
    )
    (output / "RESULTS_INTERPRETATION.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    repeats = 3 if args.quick else 20
    summaries = {family: run_family(family, output, repeats) for family in FAMILIES}
    boundary = cross_family_boundary(summaries, output)
    combined = {
        "method": "known same-family dataset -> RDChiral exact groups -> learned edit signature -> unordered endpoint role alignment -> parent template",
        "family_chemistry_rules_used": False,
        "test_denominator_policy": "all mapped+RDChiral technical-success records; no chemistry gate",
        "families": summaries,
        "cross_family_boundary": boundary,
    }
    dump_json(output / "combined_summary.json", combined)
    create_figures(summaries, boundary, output)
    write_interpretation(summaries, boundary, output)
    print(f"results={output}", flush=True)


if __name__ == "__main__":
    main()
