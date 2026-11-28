from __future__ import annotations

"""Extract rotation/translation-invariant 3D and bond descriptors.

The Cartesian coordinates themselves are deliberately not exported as model
features.  Instead, every descriptor is defined relative to the C--handle
reaction bond or to the molecule's gyration tensor, so rigid translations and
rotations do not change the value.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parent
SOURCE_RESULTS = (
    WORKSPACE
    / "reaction-center-platform"
    / "experiments"
    / "suzuki_feature_validation"
    / "results"
)
MAPPING_CSV = SOURCE_RESULTS / "substrate_component_mapping.csv"
XTB_CSV = SOURCE_RESULTS / "xtb_unique_substrate_features.csv"
XTB_RUNS = SOURCE_RESULTS / "xtb_unique_substrates"
OUTPUT_CSV = HERE / "xtb_3d_bond_invariant_features.csv"
REPORT_JSON = HERE / "xtb_3d_bond_invariant_report.json"


def angle_degrees(left: np.ndarray, vertex: np.ndarray, right: np.ndarray) -> float:
    first = left - vertex
    second = right - vertex
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return float("nan")
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def point_plane_distance(point: np.ndarray, plane_points: np.ndarray) -> float:
    if len(plane_points) < 3:
        return float("nan")
    centered = plane_points - plane_points.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    normal = vectors[-1]
    return float(abs(np.dot(point - plane_points.mean(axis=0), normal)))


def percent_buried_volume(
    coordinates: np.ndarray,
    atomic_numbers: np.ndarray,
    center_index: int,
    excluded_indices: set[int],
    sphere_radius: float = 3.5,
    spacing: float = 0.20,
) -> float:
    """Deterministic grid estimate of occupied volume around the center.

    This is a reaction-center occupancy descriptor, not a SambVca value: the
    grid, radius and excluded atoms are fixed here and reported explicitly.
    """

    axis = np.arange(-sphere_radius, sphere_radius + spacing * 0.5, spacing)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.sum(grid * grid, axis=1) <= sphere_radius**2
    grid = grid[inside] + coordinates[center_index]
    occupied = np.zeros(len(grid), dtype=bool)
    periodic_table = Chem.GetPeriodicTable()
    for atom_index, atomic_number in enumerate(atomic_numbers):
        if atom_index in excluded_indices:
            continue
        radius = float(periodic_table.GetRvdw(int(atomic_number)))
        delta = grid - coordinates[atom_index]
        occupied |= np.sum(delta * delta, axis=1) <= radius**2
    return float(100.0 * occupied.mean())


def parse_wbo(path: Path, n_atoms: int) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    totals = np.zeros(n_atoms, dtype=float)
    bonds: list[tuple[int, int, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            left, right = int(fields[0]) - 1, int(fields[1]) - 1
            order = float(fields[2])
        except ValueError:
            continue
        if not (0 <= left < n_atoms and 0 <= right < n_atoms):
            raise ValueError(f"Invalid WBO atom index in {path}: {line}")
        totals[left] += order
        totals[right] += order
        bonds.append((left, right, order))
    if not bonds:
        raise ValueError(f"No Wiberg bond orders parsed from {path}")
    return totals, bonds


def quadrupole_anisotropy(record: pd.Series) -> float:
    tensor = np.array(
        [
            [record["global_quad_full_xx"], record["global_quad_full_xy"], record["global_quad_full_xz"]],
            [record["global_quad_full_xy"], record["global_quad_full_yy"], record["global_quad_full_yz"]],
            [record["global_quad_full_xz"], record["global_quad_full_yz"], record["global_quad_full_zz"]],
        ],
        dtype=float,
    )
    eigenvalues = np.linalg.eigvalsh(tensor)
    traceless = eigenvalues - eigenvalues.mean()
    return float(np.sqrt(np.sum(traceless * traceless)))


def extract_one(mapping: pd.Series, xtb: pd.Series) -> dict[str, object]:
    component_id = str(mapping["component_id"])
    conformer = int(xtb["selected_conformer"])
    run_dir = XTB_RUNS / component_id / f"conf_{conformer:02d}"
    mol_path = run_dir / "xtbopt.mol"
    wbo_path = run_dir / "wbo"
    mol = Chem.MolFromMolFile(str(mol_path), removeHs=False, sanitize=True)
    if mol is None:
        raise ValueError(f"RDKit could not read {mol_path}")
    conformer_object = mol.GetConformer()
    coordinates = np.array(
        [list(conformer_object.GetAtomPosition(index)) for index in range(mol.GetNumAtoms())],
        dtype=float,
    )
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=int)
    center_index = int(mapping["center_carbon_index_0b"])
    handle_index = int(mapping["handle_atom_index_0b"])
    if mol.GetBondBetweenAtoms(center_index, handle_index) is None:
        raise AssertionError(f"Mapped reactive atoms are not bonded in {component_id}")

    center = coordinates[center_index]
    handle = coordinates[handle_index]
    center_neighbors = [atom.GetIdx() for atom in mol.GetAtomWithIdx(center_index).GetNeighbors()]
    scaffold_neighbors = [index for index in center_neighbors if index != handle_index]
    angles = np.array(
        [angle_degrees(handle, center, coordinates[index]) for index in scaffold_neighbors],
        dtype=float,
    )
    all_neighbor_points = coordinates[center_neighbors]

    heavy = coordinates[atomic_numbers > 1]
    heavy_centered = heavy - heavy.mean(axis=0)
    gyration = (heavy_centered.T @ heavy_centered) / len(heavy_centered)
    eigenvalues = np.maximum(np.linalg.eigvalsh(gyration), 0.0)
    eigenvalues.sort()
    eigen_sum = float(eigenvalues.sum())
    asphericity = float(
        (
            (eigenvalues[2] - eigenvalues[1]) ** 2
            + (eigenvalues[1] - eigenvalues[0]) ** 2
            + (eigenvalues[2] - eigenvalues[0]) ** 2
        )
        / (2.0 * eigen_sum**2)
    ) if eigen_sum > 0 else 0.0
    pairwise = heavy[:, None, :] - heavy[None, :, :]
    max_extent = float(np.sqrt(np.sum(pairwise * pairwise, axis=2)).max())

    axis_vector = center - handle
    axis_unit = axis_vector / np.linalg.norm(axis_vector)
    scaffold_indices = [
        index for index in range(mol.GetNumAtoms()) if index not in {center_index, handle_index}
    ]
    scaffold_vectors = coordinates[scaffold_indices] - center
    axial_projection = scaffold_vectors @ axis_unit
    radial = np.linalg.norm(
        scaffold_vectors - axial_projection[:, None] * axis_unit[None, :], axis=1
    )
    periodic_table = Chem.GetPeriodicTable()
    scaffold_radii = np.array(
        [periodic_table.GetRvdw(int(atomic_numbers[index])) for index in scaffold_indices],
        dtype=float,
    )

    wbo_totals, wbo_bonds = parse_wbo(wbo_path, mol.GetNumAtoms())
    reactive_candidates = [
        value
        for left, right, value in wbo_bonds
        if {left, right} == {center_index, handle_index}
    ]
    if len(reactive_candidates) != 1:
        raise AssertionError(f"Reactive WBO not uniquely found for {component_id}")
    reactive_wbo = float(reactive_candidates[0])
    center_total_wbo = float(wbo_totals[center_index])

    return {
        "component_id": component_id,
        "source_role": mapping["source_role"],
        "handle_type": mapping["handle_type"],
        "handle_element": mapping["handle_element"],
        "selected_conformer": conformer,
        "geometry_source": "GFN2-xTB optimized selected conformer",
        "geom_reactive_bond_length_angstrom": float(np.linalg.norm(center - handle)),
        "geom_center_handle_neighbor_angle_mean_deg": float(np.nanmean(angles)),
        "geom_center_handle_neighbor_angle_std_deg": float(np.nanstd(angles, ddof=0)),
        "geom_center_handle_neighbor_angle_min_deg": float(np.nanmin(angles)),
        "geom_center_handle_neighbor_angle_max_deg": float(np.nanmax(angles)),
        "geom_center_angle_mean_abs_deviation_from_120_deg": float(np.nanmean(np.abs(angles - 120.0))),
        "geom_center_pyramidalization_angstrom": point_plane_distance(center, all_neighbor_points),
        "geom_center_vbur_scaffold_3p5_pct": percent_buried_volume(
            coordinates,
            atomic_numbers,
            center_index,
            {center_index, handle_index},
        ),
        "geom_axis_scaffold_radial_extent_vdw_angstrom": float(np.max(radial + scaffold_radii)),
        "geom_axis_scaffold_radial_rms_angstrom": float(np.sqrt(np.mean(radial * radial))),
        "geom_axis_scaffold_forward_extent_angstrom": float(np.max(axial_projection + scaffold_radii)),
        "geom_axis_scaffold_backward_extent_angstrom": float(np.max(-axial_projection + scaffold_radii)),
        "geom_global_radius_gyration_angstrom": float(math.sqrt(eigen_sum)),
        "geom_global_asphericity_normalized": asphericity,
        "geom_global_max_heavy_atom_extent_angstrom": max_extent,
        "xtb_reactive_bond_wbo_reparsed": reactive_wbo,
        "xtb_center_total_wbo": center_total_wbo,
        "xtb_handle_total_wbo": float(wbo_totals[handle_index]),
        "xtb_reactive_wbo_fraction_of_center": reactive_wbo / center_total_wbo,
        "xtb_quadrupole_anisotropy": quadrupole_anisotropy(xtb),
    }


def main() -> None:
    mapping = pd.read_csv(MAPPING_CSV)
    xtb = pd.read_csv(XTB_CSV).set_index("component_id")
    rows = [extract_one(record, xtb.loc[str(record["component_id"])]) for _, record in mapping.iterrows()]
    frame = pd.DataFrame(rows).sort_values("component_id")
    if len(frame) != 11 or frame["component_id"].nunique() != 11:
        raise AssertionError("Expected exactly 11 unique Perera components")
    numeric = frame.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise AssertionError("Non-finite invariant feature detected")
    expected_lengths = xtb.loc[frame["component_id"], "local_reactive_bond_length_angstrom"].to_numpy(float)
    if not np.allclose(frame["geom_reactive_bond_length_angstrom"], expected_lengths, atol=2e-4):
        raise AssertionError("Reparsed geometry does not match the existing reactive-bond lengths")
    expected_wbo = xtb.loc[frame["component_id"], "local_reactive_bond_wbo"].to_numpy(float)
    if not np.allclose(frame["xtb_reactive_bond_wbo_reparsed"], expected_wbo, atol=1e-9):
        raise AssertionError("Reparsed WBO does not match the existing values")
    frame.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    report = {
        "status": "passed",
        "n_components": int(len(frame)),
        "coordinate_policy": "raw x/y/z coordinates excluded; only rigid-body-invariant descriptors exported",
        "geometry_source": "selected GFN2-xTB optimized conformer; not an independently optimized DFT geometry",
        "buried_volume_definition": "0.20 A grid within 3.5 A of reactive carbon; center and handle atoms excluded; remaining vdW spheres counted",
        "n_numeric_features": int(len(numeric.columns)),
        "all_numeric_finite": True,
        "reactive_length_crosscheck_atol": 2e-4,
        "reactive_wbo_crosscheck_atol": 1e-9,
        "output_csv": str(OUTPUT_CSV),
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
