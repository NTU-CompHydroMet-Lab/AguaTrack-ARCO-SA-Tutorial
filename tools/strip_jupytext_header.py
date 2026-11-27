"""Post-process jupytext-generated notebooks for a clean Colab read.

After `jupytext --sync notebooks/*.py` regenerates the .ipynb files, run
this script to:

  1. Drop the leading raw YAML header cell that jupytext writes on
     conversion (it's required round-trip metadata in the .py source but
     is noise in the rendered .ipynb).
  2. With --clear-outputs only: clear all cell outputs and reset execution
     counts. The published notebooks keep their outputs, so that readers
     see the results without running them; regenerate them with
     `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

Usage:
    uv run python tools/strip_jupytext_header.py [--clear-outputs]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NOTEBOOKS = sorted(Path("notebooks").glob("*.ipynb"))


def clean_one(path: Path, clear_outputs: bool) -> tuple[bool, bool]:
    nb = json.loads(path.read_text())
    stripped = False
    cleared = False

    if nb["cells"] and nb["cells"][0]["cell_type"] == "raw":
        first = "".join(nb["cells"][0].get("source", []))
        if first.startswith("---") and "jupytext" in first:
            nb["cells"].pop(0)
            stripped = True

    for cell in nb["cells"] if clear_outputs else []:
        if cell["cell_type"] == "code":
            if cell.get("outputs"):
                cell["outputs"] = []
                cleared = True
            if cell.get("execution_count") is not None:
                cell["execution_count"] = None
                cleared = True

    if stripped or cleared:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return stripped, cleared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clear-outputs", action="store_true", help="also clear outputs and execution counts")
    args = parser.parse_args()
    for p in NOTEBOOKS:
        stripped, cleared = clean_one(p, args.clear_outputs)
        flags = []
        if stripped:
            flags.append("header")
        if cleared:
            flags.append("outputs")
        msg = ", ".join(flags) if flags else "clean"
        print(f"  {p}: {msg}")


if __name__ == "__main__":
    main()
