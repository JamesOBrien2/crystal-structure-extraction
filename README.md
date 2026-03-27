# Crystal Structure Extraction

A tool to extract a single molecular fragment from a CIF crystal structure and write it as an XYZ file. Handles disordered structures, tries multiple bond-detection strategies (OpenBabelNN, CovalentBondNN, JmolNN), and validates the result with graph connectivity checks.

## Installation

Requires Python 3.10+.

```bash
pip install .
```

For development (includes pytest):

```bash
pip install -e ".[dev]"
```

### Optional: OpenBabel

For the best bond detection and hydrogen addition (`--add-hydrogens`), install OpenBabel and its Python bindings:

```bash
conda install -c conda-forge openbabel
```

The tool works without OpenBabel but will fall back to other bonding strategies.

## Usage

### CLI

```bash
extract-molecule input.cif -o output.xyz
```

Options:

| Flag | Description |
|---|---|
| `-o, --output` | Path to output `.xyz` file (required) |
| `--add-hydrogens` | Add hydrogens via OpenBabel |
| `--selection` | Molecule selection policy (default: `largest`) |
| `--debug` | Print xyzgraph debug report |

### Python API

```python
from pathlib import Path
from crystal_extractor import extract_molecule_from_cif

result = extract_molecule_from_cif(
    cif_path=Path("input.cif"),
    output_xyz=Path("output.xyz"),
)

print(result.selected_atom_count)
print(result.neighbor_strategy)
```

## Running Tests

```bash
pytest
```
