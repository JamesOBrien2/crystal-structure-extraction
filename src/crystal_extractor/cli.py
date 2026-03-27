from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import CrystalExtractionError, extract_molecule_from_cif


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="extract-molecule",
        description="Extract a single molecule from a CIF crystal and write XYZ output.",
    )
    parser.add_argument("input_cif", help="Path to input .cif file")
    parser.add_argument("-o", "--output", required=True, help="Path to output .xyz file")
    parser.add_argument(
        "--selection",
        default="largest",
        choices=["largest"],
        help="Molecule selection policy (default: largest)",
    )
    parser.add_argument(
        "--add-hydrogens",
        action="store_true",
        help="Add hydrogens to the extracted molecule using OpenBabel",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print xyzgraph debug report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        result = extract_molecule_from_cif(
            cif_path=Path(args.input_cif),
            output_xyz=Path(args.output),
            add_hydrogens=args.add_hydrogens,
            selection=args.selection,
            debug=args.debug,
        )
    except CrystalExtractionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {result.selected_atom_count}-atom molecule to {result.output_xyz} "
        f"(resolved disorder sites: {result.disorder_sites_resolved}; "
        f"strategy: {result.neighbor_strategy}; "
        f"refined components: {result.refined_components})."
    )
    if args.debug and result.xyzgraph_report:
        print(result.xyzgraph_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
