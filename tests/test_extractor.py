from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.io.cif import CifWriter
from pymatgen.io.xyz import XYZ

from crystal_extractor import core
from crystal_extractor.core import (
    NonMolecularCrystalError,
    _neighbor_strategies,
    _prune_hydrogen_overcoordination,
    _resolve_disorder,
    _select_component_nodes,
    _select_molecule,
    extract_molecule_from_cif,
)


def _write_cif(structure: Structure, path):
    CifWriter(structure).write_file(str(path))


def _structure_from_cartesian(species, cart_coords, a=25.0) -> Structure:
    lattice = Lattice.cubic(a)
    frac_coords = np.array(cart_coords, dtype=float) / a
    return Structure(lattice, species, frac_coords)


def _water_cart_coords(origin):
    ox, oy, oz = origin
    return [
        ("O", [ox, oy, oz]),
        ("H", [ox + 0.96, oy, oz]),
        ("H", [ox - 0.24, oy + 0.93, oz]),
    ]


def _methane_cart_coords(origin):
    cx, cy, cz = origin
    return [
        ("C", [cx, cy, cz]),
        ("H", [cx + 1.09, cy, cz]),
        ("H", [cx - 0.36, cy + 1.03, cz]),
        ("H", [cx - 0.36, cy - 0.52, cz + 0.90]),
        ("H", [cx - 0.36, cy - 0.52, cz - 0.90]),
    ]


def test_resolve_disorder_uses_highest_occupancy_species():
    structure = Structure(
        lattice=Lattice.cubic(10),
        species=[{"C": 0.6, "N": 0.4}, "O"],
        coords=[[0, 0, 0], [0.25, 0.25, 0.25]],
    )

    resolved, resolved_count = _resolve_disorder(structure)

    assert resolved_count == 1
    assert sorted(site.specie.symbol for site in resolved) == ["C", "O"]


def test_select_largest_is_deterministic_on_tie():
    mol_a = Molecule(["C", "H"], [[0, 0, 0], [0, 0, 1]])
    mol_b = Molecule(["C", "H"], [[0, 0, 0], [0, 0, 2]])

    selected_1 = _select_molecule([mol_a, mol_b], selection="largest")
    selected_2 = _select_molecule([mol_b, mol_a], selection="largest")

    assert float(np.max(selected_1.cart_coords[:, 2])) == pytest.approx(2.0)
    assert float(np.max(selected_2.cart_coords[:, 2])) == pytest.approx(2.0)


def test_extracts_single_molecule_from_repeated_molecular_crystal(tmp_path):
    entries = _water_cart_coords((2.0, 2.0, 2.0)) + _water_cart_coords((10.0, 10.0, 10.0))
    species = [sym for sym, _ in entries]
    coords = [coord for _, coord in entries]
    structure = _structure_from_cartesian(species, coords, a=25.0)

    cif_path = tmp_path / "repeated_water.cif"
    out_path = tmp_path / "molecule.xyz"
    _write_cif(structure, cif_path)

    result = extract_molecule_from_cif(cif_path, out_path)

    molecule = XYZ.from_file(str(out_path)).molecule
    assert out_path.exists()
    assert result.selected_atom_count == 3
    assert len(molecule) == 3
    assert result.detected_unique_molecules == 1


def test_multi_component_crystal_selects_largest_component(tmp_path):
    entries = _water_cart_coords((2.0, 2.0, 2.0)) + _methane_cart_coords((14.0, 14.0, 14.0))
    species = [sym for sym, _ in entries]
    coords = [coord for _, coord in entries]
    structure = _structure_from_cartesian(species, coords, a=30.0)

    cif_path = tmp_path / "water_methane.cif"
    out_path = tmp_path / "largest.xyz"
    _write_cif(structure, cif_path)

    result = extract_molecule_from_cif(cif_path, out_path)

    molecule = XYZ.from_file(str(out_path)).molecule
    assert result.selected_atom_count == 5
    assert len(molecule) == 5


def test_non_molecular_crystal_raises_error(tmp_path):
    structure = Structure.from_spacegroup(
        "Fm-3m",
        lattice=Lattice.cubic(5.64),
        species=["Na", "Cl"],
        coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
    )

    cif_path = tmp_path / "nacl.cif"
    out_path = tmp_path / "should_not_exist.xyz"
    _write_cif(structure, cif_path)

    with pytest.raises(NonMolecularCrystalError):
        extract_molecule_from_cif(cif_path, out_path)


def test_add_hydrogens_flag_uses_hydrogen_helper(monkeypatch, tmp_path):
    entries = _water_cart_coords((2.0, 2.0, 2.0))
    species = [sym for sym, _ in entries]
    coords = [coord for _, coord in entries]
    structure = _structure_from_cartesian(species, coords, a=20.0)

    cif_path = tmp_path / "water.cif"
    out_path = tmp_path / "water.xyz"
    _write_cif(structure, cif_path)

    called = {"count": 0}

    def fake_add_hydrogens(molecule):
        called["count"] += 1
        return molecule

    monkeypatch.setattr(core, "_add_hydrogens", fake_add_hydrogens)

    result = extract_molecule_from_cif(cif_path, out_path, add_hydrogens=True)

    assert result.add_hydrogens is True
    assert called["count"] == 1


def test_prune_hydrogen_overcoordination_keeps_nearest_neighbor():
    atoms = [
        ("H", (0.0, 0.0, 0.0)),
        ("O", (1.0, 0.0, 0.0)),
        ("O", (2.0, 0.0, 0.0)),
    ]
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (0, 2)])

    cleaned = _prune_hydrogen_overcoordination(graph, atoms)

    assert set(cleaned.edges()) == {(0, 1)}


def test_component_selection_prefers_non_hydrogen_content_on_tie():
    atoms = [
        ("H", (0.0, 0.0, 0.0)),
        ("O", (1.0, 0.0, 0.0)),
        ("C", (2.0, 0.0, 0.0)),
        ("O", (3.0, 0.0, 0.0)),
    ]
    components = [{0, 1}, {2, 3}]

    selected = _select_component_nodes(components, atoms)

    assert selected == [2, 3]


def test_neighbor_strategies_skip_openbabel_when_unavailable(monkeypatch):
    class _BrokenOpenBabelNN:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("OpenBabel unavailable")

    monkeypatch.setattr(core, "OpenBabelNN", _BrokenOpenBabelNN)

    strategies = _neighbor_strategies()
    names = [name for name, _ in strategies]

    assert "OpenBabelNN" not in names
    assert "CovalentBondNN" in names
    assert "JmolNN" in names


def test_partial_occupancy_overlap_prunes_alternates():
    structure = Structure(
        lattice=Lattice.cubic(10),
        species=[{"C": 0.5}, {"C": 0.5}, "O"],
        coords=[[0.100, 0.100, 0.100], [0.103, 0.100, 0.100], [0.5, 0.5, 0.5]],
    )

    resolved, _ = _resolve_disorder(structure)

    # One of the overlapping 50/50 carbon positions should be removed.
    assert len(resolved) == 2
    assert sorted(site.specie.symbol for site in resolved) == ["C", "O"]


def test_non_overlapping_partial_sites_are_retained():
    structure = Structure(
        lattice=Lattice.cubic(10),
        species=[{"C": 0.5}, {"C": 0.5}, "O"],
        coords=[[0.100, 0.100, 0.100], [0.200, 0.200, 0.200], [0.5, 0.5, 0.5]],
    )

    resolved, _ = _resolve_disorder(structure)

    assert len(resolved) == 3
