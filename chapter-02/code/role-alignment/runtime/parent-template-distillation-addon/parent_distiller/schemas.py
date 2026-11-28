from __future__ import annotations

from pydantic import BaseModel, Field


class DistillRequest(BaseModel):
    run_id: str
    family_hint: str | None = None
    sample_size: int = Field(default=20, ge=0, le=100000)
    target_coverage: float = Field(default=0.95, ge=0.0, le=1.0)
    max_parent_templates: int = Field(default=3, ge=1, le=20)
    max_broadness_risk: float = Field(default=0.50, ge=0.0, le=1.0)
    min_role_completion: float = Field(default=0.90, ge=0.0, le=1.0)
    strategy: str = "graph_edit_lattice_v1"


class RegisterRequest(BaseModel):
    distillation_id: str
    template_names: list[str] = Field(default_factory=list)
    platform_api_base: str | None = None
    overwrite: bool = False
    enable_for_matching: bool = True
