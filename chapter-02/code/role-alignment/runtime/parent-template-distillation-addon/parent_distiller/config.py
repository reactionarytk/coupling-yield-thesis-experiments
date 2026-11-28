from __future__ import annotations

import os
import re
import sys
from pathlib import Path


ADDON_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_ROOT = ADDON_ROOT.parent
BACKEND_ROOT = PLATFORM_ROOT / "backend"
SOURCE_RESULTS_ROOT = BACKEND_ROOT / "workspace" / "template_extraction_results"
ADDON_WORKSPACE = ADDON_ROOT / "workspace"
DISTILLATION_ROOT = ADDON_WORKSPACE / "distillations"
STATIC_ROOT = ADDON_ROOT / "static"
DEFAULT_PLATFORM_API_BASE = os.getenv(
    "PARENT_TEMPLATE_PLATFORM_API",
    "http://127.0.0.1:8000/api",
).rstrip("/")


def bootstrap_platform_backend() -> None:
    backend = str(BACKEND_ROOT.resolve())
    if backend not in sys.path:
        sys.path.insert(0, backend)


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not cleaned:
        raise ValueError("Identifier must contain at least one safe character.")
    return cleaned


def source_report_path(run_id: str) -> Path:
    safe_run = safe_id(run_id)
    root = SOURCE_RESULTS_ROOT.resolve()
    path = (root / safe_run / "template_extraction_report.json").resolve()
    if path.parent.parent != root:
        raise ValueError("Invalid source run path.")
    if not path.exists():
        raise FileNotFoundError(f"Template extraction report not found for run: {safe_run}")
    return path


def distillation_dir(distillation_id: str) -> Path:
    safe_run = safe_id(distillation_id)
    root = DISTILLATION_ROOT.resolve()
    path = (root / safe_run).resolve()
    if path.parent != root:
        raise ValueError("Invalid distillation path.")
    return path


def artifact_path(distillation_id: str, artifact_name: str) -> Path:
    allowed = {
        "report": "distillation_report.json",
        "source_evidence": "source_extraction_evidence.json",
        "template_package": "parent_template_package.json",
        "candidate_scores": "candidate_scores.csv",
        "residual_records": "residual_records.csv",
    }
    if artifact_name not in allowed:
        raise KeyError(f"Unknown artifact: {artifact_name}")
    root = distillation_dir(distillation_id)
    path = (root / allowed[artifact_name]).resolve()
    if path.parent != root.resolve():
        raise ValueError("Invalid artifact path.")
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_name}")
    return path


bootstrap_platform_backend()
