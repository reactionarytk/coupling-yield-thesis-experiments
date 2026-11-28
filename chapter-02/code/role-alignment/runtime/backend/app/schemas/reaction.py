from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.template_models import TemplateInstance


MappingBackend = Literal["localmapper", "rxnmapper_v2", "auto"]


class ReactionAnalyzeRequest(BaseModel):
    reactants: list[str] = Field(default_factory=list)
    product: str
    reaction: str | None = None
    mapped_reaction: str | None = None
    reaction_type: str = "auto"
    run_mapping: bool = True


class ReactionAnalyzeResponse(BaseModel):
    reaction: str | None
    mapped_reaction: str | None
    mapping_status: str
    template_instance: TemplateInstance
    diagnostics: dict = Field(default_factory=dict)


class ReactionCenterExtractRequest(BaseModel):
    reactants: list[str] = Field(default_factory=list)
    product: str | None = None
    reaction: str | None = None
    mapped_reaction: str | None = None
    run_mapping: bool = True
    mapping_backend: MappingBackend = "localmapper"
    radius: int = Field(default=1, ge=0, le=3)


class ReactionCenterAtom(BaseModel):
    mapnum: int
    is_core: bool
    symbol: str | None = None
    side: str = "unknown"
    center_layer: str = "unknown"
    feature_usage: str = "unknown"
    reactant_mol_idx: int | None = None
    reactant_atom_idx: int | None = None
    product_mol_idx: int | None = None
    product_atom_idx: int | None = None
    reasons: list[str] = Field(default_factory=list)
    reactant_props: dict[str, Any] = Field(default_factory=dict)
    product_props: dict[str, Any] = Field(default_factory=dict)


class ReactionCenterExtractResponse(BaseModel):
    reaction: str | None
    mapped_reaction: str | None
    mapping_status: str
    extraction_status: str
    events: list[dict[str, Any]] = Field(default_factory=list)
    core_center_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    product_retained_core_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    reactant_only_core_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    product_only_core_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    context_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    expanded_center_atoms: list[ReactionCenterAtom] = Field(default_factory=list)
    center_bonds: list[dict[str, Any]] = Field(default_factory=list)
    center_summary: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class UploadResponse(BaseModel):
    project_id: str
    filename: str
    rows: int | None = None
    columns: list[str] = Field(default_factory=list)
    inferred_schema: dict = Field(default_factory=dict)
