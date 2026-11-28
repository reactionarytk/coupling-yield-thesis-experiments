from __future__ import annotations

from pydantic import BaseModel, Field


class BondFeatureDef(BaseModel):
    name: str
    role_a: str
    role_b: str


class AngleFeatureDef(BaseModel):
    name: str
    role_a: str
    role_b: str
    role_c: str


class ReactionTemplate(BaseModel):
    name: str
    family: str
    superfamily: str
    description: str
    role_groups: dict[str, str]
    feature_roles: list[str]
    role_smarts: dict[str, list[str]] = Field(default_factory=dict)
    reaction_smarts: list[str] = Field(default_factory=list)
    required_new_bonds: int = 1
    tags: list[str] = Field(default_factory=list)
    bond_features: dict[str, list[BondFeatureDef]] = Field(default_factory=dict)
    angle_features: dict[str, list[AngleFeatureDef]] = Field(default_factory=dict)
    matcher_status: str = "implemented"


class TemplateInstance(BaseModel):
    template_name: str
    family: str
    superfamily: str
    matched: bool
    roles: dict[str, int | None] = Field(default_factory=dict)
    role_symbols: dict[str, str | None] = Field(default_factory=dict)
    role_local_idx: dict[str, int | None] = Field(default_factory=dict)
    role_indices: dict[str, int | None] = Field(default_factory=dict)
    role_groups: dict[str, str] = Field(default_factory=dict)
    group_mol_index: dict[str, int] = Field(default_factory=dict)
    smarts_matches: dict = Field(default_factory=dict)
    diagnostics: dict = Field(default_factory=dict)


def unmatched_instance(
    template: ReactionTemplate,
    error: str,
    diagnostics: dict | None = None,
) -> TemplateInstance:
    return TemplateInstance(
        template_name=template.name,
        family=template.family,
        superfamily=template.superfamily,
        matched=False,
        roles={role: None for role in template.feature_roles},
        role_symbols={role: None for role in template.feature_roles},
        role_local_idx={role: None for role in template.feature_roles},
        role_groups=template.role_groups,
        diagnostics={"error": error, **(diagnostics or {})},
    )


def unmatched_route(failures: list[dict]) -> TemplateInstance:
    return TemplateInstance(
        template_name="UNMATCHED",
        family="UNMATCHED",
        superfamily="UNMATCHED",
        matched=False,
        diagnostics={"routing_failures": failures},
    )
