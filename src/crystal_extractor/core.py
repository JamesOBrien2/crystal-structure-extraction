from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import networkx as nx
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import CovalentBondNN, JmolNN, OpenBabelNN
from pymatgen.core import Element
from pymatgen.core import Molecule, Structure
from pymatgen.io.xyz import XYZ
from xyzgraph import build_graph, graph_debug_report


class CrystalExtractionError(Exception):
    """Base error class for crystal extraction failures."""


class NonMolecularCrystalError(CrystalExtractionError):
    """Raised when the crystal does not contain finite molecular components."""


class GraphValidationError(CrystalExtractionError):
    """Raised when xyzgraph validation fails on the extracted molecule."""


class HydrogenAdditionError(CrystalExtractionError):
    """Raised when optional hydrogen addition fails."""


@dataclass(frozen=True)
class ExtractionResult:
    input_cif: Path
    output_xyz: Path
    selected_atom_count: int
    detected_unique_molecules: int
    selection: str
    add_hydrogens: bool
    disorder_sites_resolved: int
    neighbor_strategy: str
    refined_components: int
    xyzgraph_nodes: int
    xyzgraph_edges: int
    xyzgraph_report: str | None = None


def extract_molecule_from_cif(
    cif_path: str | Path,
    output_xyz: str | Path,
    add_hydrogens: bool = False,
    selection: str = "largest",
    debug: bool = False,
) -> ExtractionResult:
    """
    Extract one molecule from a CIF crystal and write it as XYZ.

    Parameters
    ----------
    cif_path
        Input CIF file path.
    output_xyz
        Output XYZ file path.
    add_hydrogens
        If True, adds hydrogens with OpenBabel via pymatgen's BabelMolAdaptor.
    selection
        Molecule selection policy. Currently only "largest" is supported.
    debug
        If True, include xyzgraph report in the result.
    """
    if selection != "largest":
        raise ValueError(f"Unsupported selection policy: {selection!r}")

    input_path = Path(cif_path)
    output_path = Path(output_xyz)

    structure = _load_structure(input_path)
    ordered_structure, resolved_count = _resolve_disorder(structure)

    molecules, strategy_name = _extract_unique_molecules(ordered_structure)
    if not molecules:
        raise NonMolecularCrystalError(
            "No finite molecular subgraphs found; likely non-molecular/extended crystal."
        )
    if max(len(mol) for mol in molecules) < 2:
        raise NonMolecularCrystalError(
            "Only monoatomic fragments detected; likely ionic/non-molecular crystal."
        )

    selected = _select_molecule(molecules, selection=selection)
    if add_hydrogens:
        selected = _add_hydrogens(selected)

    selected, graph, refined_components = _refine_molecule_via_xyzgraph(selected)

    if graph.number_of_nodes() == 0:
        raise GraphValidationError("xyzgraph returned an empty graph for the extracted molecule.")
    if not nx.is_connected(graph):
        raise GraphValidationError(
            "xyzgraph graph is disconnected for extracted molecule; refusing ambiguous output."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    XYZ(selected).write_file(str(output_path))

    report = graph_debug_report(graph, include_h=True) if debug else None
    return ExtractionResult(
        input_cif=input_path,
        output_xyz=output_path,
        selected_atom_count=len(selected),
        detected_unique_molecules=len(molecules),
        selection=selection,
        add_hydrogens=add_hydrogens,
        disorder_sites_resolved=resolved_count,
        neighbor_strategy=strategy_name,
        refined_components=refined_components,
        xyzgraph_nodes=graph.number_of_nodes(),
        xyzgraph_edges=graph.number_of_edges(),
        xyzgraph_report=report,
    )


def _resolve_disorder(structure: Structure) -> tuple[Structure, int]:
    """Resolve disorder and prune overlapping partial-occupancy alternatives."""
    candidates: list[dict] = []
    resolved_count = 0

    for site in structure.sites:
        if site.is_ordered:
            candidates.append(
                {
                    "specie": site.specie,
                    "frac": site.frac_coords,
                    "occ": 1.0,
                    "is_partial": False,
                }
            )
            continue

        resolved_count += 1
        picked_species, picked_occ = _pick_highest_occupancy_species(site.species)
        candidates.append(
            {
                "specie": picked_species,
                "frac": site.frac_coords,
                "occ": float(picked_occ),
                "is_partial": float(picked_occ) < 0.999,
            }
        )

    selected = _select_non_overlapping_candidates(candidates, structure)
    species = [row["specie"] for row in selected]
    frac_coords = [row["frac"] for row in selected]

    ordered = Structure(
        lattice=structure.lattice,
        species=species,
        coords=frac_coords,
        coords_are_cartesian=False,
        to_unit_cell=True,
    )
    return ordered, resolved_count


def _pick_highest_occupancy_species(species_map) -> tuple[object, float]:
    """
    Pick highest occupancy species deterministically.

    Ties are broken by species string for stable behavior.
    """
    ranked = sorted(species_map.items(), key=lambda item: (-float(item[1]), str(item[0])))
    non_dummy = [item for item in ranked if str(item[0]).upper() not in {"X", "DUMMYSPECIE"}]
    if non_dummy:
        specie, occ = non_dummy[0]
        return specie, float(occ)
    specie, occ = ranked[0]
    return specie, float(occ)


def _select_non_overlapping_candidates(candidates: list[dict], structure: Structure) -> list[dict]:
    """
    Greedy maximum-occupancy selection for partial sites that overlap physically.

    Ordered/full-occupancy atoms are kept first. Partial candidates are then added in
    descending occupancy order only if they do not create implausibly short contacts.
    """
    kept: list[dict] = [c for c in candidates if not c["is_partial"]]
    partials = [c for c in candidates if c["is_partial"]]
    partials.sort(
        key=lambda c: (
            -c["occ"],
            str(c["specie"]),
            round(float(c["frac"][0]), 6),
            round(float(c["frac"][1]), 6),
            round(float(c["frac"][2]), 6),
        )
    )

    for candidate in partials:
        if any(_sites_conflict(candidate, other, structure) for other in kept):
            continue
        kept.append(candidate)

    return kept


def _sites_conflict(site_a: dict, site_b: dict, structure: Structure) -> bool:
    d = float(
        structure.lattice.get_distance_and_image(site_a["frac"], site_b["frac"])[0]
    )
    min_allowed = _min_nonoverlap_distance(site_a["specie"], site_b["specie"])
    return d < min_allowed


def _min_nonoverlap_distance(specie_a, specie_b) -> float:
    ra = _covalent_radius(specie_a)
    rb = _covalent_radius(specie_b)
    return 0.55 * (ra + rb)


def _covalent_radius(specie) -> float:
    symbol = getattr(specie, "symbol", str(specie))
    try:
        element = Element(symbol)
        if element.covalent_radius is not None:
            return float(element.covalent_radius)
        if element.atomic_radius is not None:
            return float(element.atomic_radius)
    except Exception:
        pass
    return 0.77


def _extract_unique_molecules(structure: Structure) -> tuple[list[Molecule], str]:
    errors: list[str] = []
    for strategy_name, strategy in _neighbor_strategies():
        try:
            structure_graph = StructureGraph.from_local_env_strategy(structure, strategy)
            molecules = list(structure_graph.get_subgraphs_as_molecules(use_weights=False))
        except Exception as exc:
            errors.append(f"{strategy_name}: {type(exc).__name__}")
            continue

        if molecules:
            return molecules, strategy_name

        loose_molecules = _extract_molecules_from_loose_supercell(structure_graph)
        if loose_molecules:
            return loose_molecules, f"{strategy_name}-loose"

    details = "; ".join(errors) if errors else "no strategies succeeded"
    raise NonMolecularCrystalError(
        f"Unable to extract finite molecules from crystal graph ({details})."
    )


def _neighbor_strategies():
    strategies: list[tuple[str, object]] = []

    try:
        strategies.append(("OpenBabelNN", OpenBabelNN(order=True)))
    except Exception:
        # OpenBabel Python bindings are optional; skip this strategy if unavailable.
        pass

    strategies.append(("CovalentBondNN", CovalentBondNN(tol=0.2, order=True)))
    strategies.append(("JmolNN", JmolNN()))
    return tuple(strategies)


def _extract_molecules_from_loose_supercell(structure_graph: StructureGraph) -> list[Molecule]:
    """
    Disorder-tolerant fallback:
    build a 3x3x3 supercell graph, drop periodic-image edges, and recluster.
    """
    supercell_sg = structure_graph * (3, 3, 3)
    graph = nx.Graph(supercell_sg.graph)
    periodic_edges = [
        (u, v)
        for u, v, data in graph.edges(data=True)
        if tuple(data.get("to_jimage", (0, 0, 0))) != (0, 0, 0)
    ]
    if periodic_edges:
        graph.remove_edges_from(periodic_edges)

    molecules: list[Molecule] = []
    for nodes in nx.connected_components(graph):
        if len(nodes) < 2:
            continue
        ordered = sorted(nodes)
        coords = [supercell_sg.structure[n].coords for n in ordered]
        species = [supercell_sg.structure[n].specie for n in ordered]
        molecules.append(Molecule(species, coords).get_centered_molecule())

    return _dedupe_molecules(molecules)


def _dedupe_molecules(molecules: Sequence[Molecule]) -> list[Molecule]:
    deduped: dict[tuple[int, str], Molecule] = {}
    for molecule in molecules:
        key = (len(molecule), molecule.composition.alphabetical_formula)
        deduped.setdefault(key, molecule)
    return list(deduped.values())


def _load_structure(input_path: Path) -> Structure:
    """
    Load CIF with relaxed occupancy checks to better tolerate heavily disordered files.
    """
    try:
        return Structure.from_file(str(input_path), check_occu=False)
    except TypeError:
        return Structure.from_file(str(input_path))


def _molecule_rank_key(mol: Molecule) -> tuple:
    rounded_points = tuple(
        sorted(
            (
                str(site.specie),
                round(float(site.x), 6),
                round(float(site.y), 6),
                round(float(site.z), 6),
            )
            for site in mol
        )
    )
    return (
        len(mol),
        mol.composition.alphabetical_formula,
        rounded_points,
    )


def _select_molecule(molecules: Sequence[Molecule], selection: str) -> Molecule:
    if selection != "largest":
        raise ValueError(f"Unsupported selection policy: {selection!r}")
    return max(molecules, key=_molecule_rank_key)


def _add_hydrogens(molecule: Molecule) -> Molecule:
    try:
        from pymatgen.io.babel import BabelMolAdaptor
    except Exception as exc:
        raise HydrogenAdditionError(
            "Hydrogen addition requires pymatgen BabelMolAdaptor/OpenBabel support."
        ) from exc

    try:
        adaptor = BabelMolAdaptor(molecule)
        adaptor.add_hydrogen()
        return adaptor.pymatgen_mol
    except Exception as exc:
        raise HydrogenAdditionError("Failed to add hydrogens via OpenBabel.") from exc


def _refine_molecule_via_xyzgraph(
    molecule: Molecule,
) -> tuple[Molecule, nx.Graph, int]:
    atoms = _molecule_to_xyzgraph_atoms(molecule)
    graph = build_graph(atoms)
    graph = _prune_hydrogen_overcoordination(graph, atoms)

    components = list(nx.connected_components(graph))
    if not components:
        raise GraphValidationError("No connected components found after graph refinement.")

    if len(components) > 1:
        selected_nodes = _select_component_nodes(components, atoms)
        molecule = _molecule_from_indices(molecule, selected_nodes)
        atoms = _molecule_to_xyzgraph_atoms(molecule)
        graph = build_graph(atoms)
        graph = _prune_hydrogen_overcoordination(graph, atoms)

    if any(_atom_symbol(atoms, i) == "H" and graph.degree[i] > 1 for i in graph.nodes):
        raise GraphValidationError(
            "Extracted graph has hydrogen overcoordination after refinement."
        )

    return molecule, graph, len(components)


def _prune_hydrogen_overcoordination(
    graph: nx.Graph,
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> nx.Graph:
    """Remove extra H-* edges by keeping only the nearest neighbor for each H."""
    cleaned = graph.copy()
    for node in list(cleaned.nodes):
        if _atom_symbol(atoms, node) != "H":
            continue

        neighbors = list(cleaned.neighbors(node))
        if len(neighbors) <= 1:
            continue

        keep = min(neighbors, key=lambda n: (_distance_between(atoms, node, n), n))
        for neighbor in neighbors:
            if neighbor == keep:
                continue
            cleaned.remove_edge(node, neighbor)
    return cleaned


def _select_component_nodes(
    components: list[set[int]],
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> list[int]:
    return max(
        (sorted(component) for component in components),
        key=lambda indices: (
            len(indices),
            sum(_atom_symbol(atoms, i) != "H" for i in indices),
            tuple(sorted(_atom_symbol(atoms, i) for i in indices)),
            tuple(indices),
        ),
    )


def _molecule_from_indices(molecule: Molecule, indices: list[int]) -> Molecule:
    species = [molecule[i].specie for i in indices]
    coords = [molecule.cart_coords[i].tolist() for i in indices]
    return Molecule(species, coords)


def _distance_between(
    atoms: list[tuple[str, tuple[float, float, float]]],
    i: int,
    j: int,
) -> float:
    xi, yi, zi = atoms[i][1]
    xj, yj, zj = atoms[j][1]
    dx = xi - xj
    dy = yi - yj
    dz = zi - zj
    return dx * dx + dy * dy + dz * dz


def _atom_symbol(atoms: list[tuple[str, tuple[float, float, float]]], index: int) -> str:
    return atoms[index][0]


def _molecule_to_xyzgraph_atoms(molecule: Molecule) -> list[tuple[str, tuple[float, float, float]]]:
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for site in molecule:
        atoms.append(
            (
                site.specie.symbol,
                (float(site.x), float(site.y), float(site.z)),
            )
        )
    return atoms
