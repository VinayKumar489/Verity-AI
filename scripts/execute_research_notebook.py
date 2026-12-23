"""
scripts/execute_research_notebook.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Executes the research notebook cells in sequential order, captures all outputs,
verifies that all figures, tables, and reports are generated without error,
and writes the execution outputs back into the notebook JSON.
"""
import io
import json
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

def run_notebook():
    nb_path = Path("research/notebooks/verity_research_evaluation.ipynb")
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    print(f"Loaded notebook with {len(nb['cells'])} cells.")
    print("Notebook format:", nb.get("nbformat"), ".", nb.get("nbformat_minor"))

    # Shared execution namespace
    ns = {
        "__file__": str(nb_path.resolve()),
        "display": lambda x: print(x if isinstance(x, (str, int, float)) else getattr(x, "to_string", lambda: str(x))()),
    }

    exec_count = 0
    errors = []

    for idx, cell in enumerate(nb["cells"]):
        cell_type = cell.get("cell_type")
        if cell_type != "code":
            continue

        exec_count += 1
        cell["execution_count"] = exec_count
        code_str = "".join(cell.get("source", []))
        
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        
        print(f"Executing Code Cell #{exec_count} (cell index {idx})...")
        
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(code_str, ns)
            
            out_text = stdout_buf.getvalue()
            err_text = stderr_buf.getvalue()
            
            outputs = []
            if out_text:
                outputs.append({
                    "output_type": "stream",
                    "name": "stdout",
                    "text": out_text.splitlines(keepends=True),
                })
                print(f"   Output ({len(out_text)} bytes)")
            if err_text:
                outputs.append({
                    "output_type": "stream",
                    "name": "stderr",
                    "text": err_text.splitlines(keepends=True),
                })
                print(f"   Stderr: {err_text[:120]}")
            
            cell["outputs"] = outputs
            
        except Exception as exc:
            err_msg = traceback.format_exc()
            print(f"   ERROR in cell {exec_count}: {exc}")
            errors.append((exec_count, exc, err_msg))
            cell["outputs"] = [{
                "output_type": "error",
                "ename": type(exc).__name__,
                "evalue": str(exc),
                "traceback": err_msg.splitlines(keepends=True),
            }]

    # Save populated notebook
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"\\nSaved executed notebook with populated outputs to: {nb_path}")

    if errors:
        print(f"FAILED: {len(errors)} error(s) occurred during execution.")
        for cnt, exc, msg in errors:
            print(f"Cell {cnt} Error:\n{msg}")
        sys.exit(1)
    else:
        print("SUCCESS: All code cells executed cleanly without errors!")

if __name__ == "__main__":
    run_notebook()

