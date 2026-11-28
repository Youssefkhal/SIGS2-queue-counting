"""Structural + syntax check for the generated Colab notebooks.

    python validate_notebook.py m1_setup_geometry.ipynb

Checks, without needing jupyter installed:
  * valid JSON, nbformat 4.5 shape, unique cell ids
  * every code cell compiles as Python after stripping %magics and !shell lines
  * markdown cells that are not empty
"""

import ast
import json
import sys
from pathlib import Path


def strip_magics(src):
    keep = []
    in_cell_magic = False
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith('%%'):
            in_cell_magic = True
            keep.append('')
        elif any(s.startswith(p) for p in ('%', '!', '?')):
            keep.append('')
        elif in_cell_magic:
            keep.append('')
        else:
            keep.append(line)
    return "\n".join(keep)


def check(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    errs = []

    if nb.get("nbformat") != 4:
        errs.append(f"nbformat is {nb.get('nbformat')}, expected 4")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        errs.append("no cells")
        cells = []

    ids = [c.get("id") for c in cells]
    if len(set(ids)) != len(ids):
        errs.append("duplicate cell ids")
    if any(i is None for i in ids):
        errs.append("cell missing id")

    n_code = 0
    for i, c in enumerate(cells):
        kind = c.get("cell_type")
        src = c.get("source")
        if isinstance(src, str):
            src = [src]
        if not isinstance(src, list) or not all(isinstance(x, str) for x in src):
            errs.append(f"cell {i}: source must be a list of strings")
            continue
        text = "".join(src)
        if not text.strip():
            errs.append(f"cell {i} ({kind}): empty")
        if kind == "code":
            n_code += 1
            if c.get("outputs") is None:
                errs.append(f"cell {i}: missing outputs")
            if "execution_count" not in c:
                errs.append(f"cell {i}: missing execution_count")
            try:
                ast.parse(strip_magics(text))
            except SyntaxError as e:
                errs.append(f"cell {i}: SyntaxError line {e.lineno}: {e.msg}")
        elif kind == "markdown":
            pass
        else:
            errs.append(f"cell {i}: unknown cell_type {kind!r}")

    print(f"{Path(path).name}: {len(cells)} cells ({n_code} code)")
    if errs:
        for e in errs:
            print("  FAIL", e)
        return 1
    print("  OK")
    return 0


if __name__ == "__main__":
    targets = sys.argv[1:] or ["m1_setup_geometry.ipynb"]
    raise SystemExit(max(check(t) for t in targets))
