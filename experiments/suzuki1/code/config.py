"""Paths for the Suzuki1 experiments and their locally held research inputs."""

from os import environ
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
INPUT = Path(environ.get("SUZUKI1_INPUT_DIR", REPO / "data-raw" / "suzuki1")).resolve()
WORK = Path(environ.get("SUZUKI1_OUTPUT_DIR", REPO / "data-raw" / "suzuki1-output")).resolve()
PILOT_OUTPUT = WORK / "pilot"
FOLLOWUP_OUTPUT = WORK / "followup"
ROLE_CODE = REPO / "chapter-02" / "code" / "role-alignment"
GRAPH_CODE = REPO / "chapter-04" / "code" / "E04_01" / "chapter4_role_model_20261009"
GNAN_CODE = Path(environ.get("SUZUKI1_GNAN_CODE", INPUT / "gnan")).resolve()
