from __future__ import annotations

from pathlib import Path

from common import RESULTS, load_json


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    summary = load_json(RESULTS / "combined_summary.json")
    require(summary["family_chemistry_rules_used"] is False, "family chemistry rules must be disabled")
    for family in ("Heck", "Suzuki"):
        item = summary["families"][family]
        require(item["induction"]["family_chemistry_rules_used"] is False, f"{family}: induction gate flag")
        require(item["split"]["group_overlap"] == 0, f"{family}: grouped split leakage")
        require(
            item["split"]["test_records"]
            == item["parent_test_metrics"]["all_technical_success_total"],
            f"{family}: test denominator mismatch",
        )
        require(item["induction"]["main_support_rate"] >= 0.90, f"{family}: weak learned main event")
        require(item["parent_test_metrics"]["strict_rate_all"] >= 0.85, f"{family}: weak parent utility")
        require(item["parent_test_metrics"]["strict_rate_main_event"] >= 0.90, f"{family}: weak main-event replay")
        require(item["exact_template_count"] > 1, f"{family}: missing compression comparison")
        require(item["feature_interface_sample_count"] == 30, f"{family}: feature sample incomplete")
        xtb = item.get("xtb_interface", {})
        require(xtb.get("sample_count") == 30, f"{family}: xTB sample missing")
        require(xtb.get("interface_success_proxy_count") == 30, f"{family}: xTB interface incomplete")
        require(xtb.get("family_chemistry_gate_used") is False, f"{family}: xTB gate flag")
        for fraction in ("0.50", "0.75"):
            stability = item["stability"]["fractions"][fraction]
            require(stability["prototype_jaccard_mean"] >= 0.80, f"{family}: unstable role prototype")
            require(stability["strict_rate_min"] >= 0.80, f"{family}: unstable held-out rate")
    require(
        summary["cross_family_boundary"]["Heck_on_Suzuki"]["match_rate_all"] <= 0.05,
        "Heck parent is too broad on Suzuki",
    )
    require(
        summary["cross_family_boundary"]["Suzuki_on_Heck"]["match_rate_all"] <= 0.05,
        "Suzuki parent is too broad on Heck",
    )
    common_source = (Path(__file__).resolve().parent / "common.py").read_text(encoding="utf-8")
    for forbidden in (
        "HALOGEN_NUMBERS",
        "requires_one_halogen",
        "requires_non_halogen_endpoint",
        "lost_boron",
        "if family ==",
    ):
        require(forbidden not in common_source, f"forbidden family-specific branch/token: {forbidden}")
    print("Family-conditioned no-chemistry-gate result verification passed.")


if __name__ == "__main__":
    main()
