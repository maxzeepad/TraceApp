"""Rebuild notebook/trace_app.ipynb from the source files.

Edit the app (app/trace_app.html) or the analysis (analysis/*.py), then run, from the repository folder:

    python tools/build_notebook.py

The notebook's text cells stay as they are; only the code cells listed below are replaced.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "notebook", "trace_app.ipynb")
read = lambda *p: open(os.path.join(ROOT, *p), encoding="utf-8").read()

# first line of the notebook cell -> new contents of that cell
CELLS = {
    "# Cell 2": read("analysis", "voice_analysis.py"),
    "# Cell 3": read("analysis", "vision_analysis.py"),
    "%%writefile trace_app.html": "%%writefile trace_app.html\n" + read("app", "trace_app.html"),
    "# Cell 7": read("analysis", "serve_cell.py"),
}

nb = json.load(open(NOTEBOOK, encoding="utf-8"))
for start, source in CELLS.items():
    cell = next((c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith(start)), None)
    if cell is None:
        raise SystemExit(f"No notebook cell starts with {start!r}")
    cell["source"] = source
    cell["outputs"], cell["execution_count"] = [], None
with open(NOTEBOOK, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, indent=1)
print("Rebuilt", os.path.relpath(NOTEBOOK, ROOT))
