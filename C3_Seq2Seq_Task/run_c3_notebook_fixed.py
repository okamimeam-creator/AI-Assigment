# run_c3_notebook_fixed.py
"""Wrapper to execute C3_notebook.ipynb with proper DLL handling for torch.
   - Adds torch's `lib` directory to the DLL search path before importing torch.
   - Executes the notebook via nbconvert's ExecutePreprocessor using the `py314` kernel.
   - Saves the executed notebook as `C3_executed_fixed.ipynb`.
   - Extracts epoch loss lines and translation demo outputs for later reporting.
"""

import os
import sys
import json
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

# ---------------------------------------------------------------------------
# Helper: add torch lib directory to DLL search path (Windows only)
# ---------------------------------------------------------------------------
def add_torch_lib_to_dll_path():
    """Search sys.path for a site‑packages entry containing "torch" and add its
    ``torch\lib`` subdirectory to the DLL search path via ``os.add_dll_directory``.
    This must run *before* importing ``torch``.
    """
    for entry in sys.path:
        if not entry:
            continue
        possible = os.path.join(entry, "torch", "lib")
        if os.path.isdir(possible):
            try:
                os.add_dll_directory(possible)
                # Store for debugging (optional)
                os.environ["TORCH_LIB_ADDED"] = possible
                return possible
            except Exception as e:
                print(f"[WARN] Failed to add dll directory {possible}: {e}", file=sys.stderr)
    # Fallback: try to locate via pip show (if pip is available)
    try:
        import subprocess, shlex
        proc = subprocess.run([sys.executable, "-m", "pip", "show", "torch"], capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if line.lower().startswith("location:"):
                loc = line.split(":", 1)[1].strip()
                possible = os.path.join(loc, "torch", "lib")
                if os.path.isdir(possible):
                    os.add_dll_directory(possible)
                    os.environ["TORCH_LIB_ADDED"] = possible
                    return possible
    except Exception:
        pass
    print("[ERROR] Could not locate torch lib directory; DLL load may still fail.", file=sys.stderr)
    return None

# Ensure the DLL path is set before any torch import occurs.
add_torch_lib_to_dll_path()
# Also prepend torch lib and Visual C++ runtime to PATH for the kernel process.
torch_lib = os.environ.get('TORCH_LIB_ADDED')
if torch_lib:
    os.environ['PATH'] = torch_lib + os.pathsep + os.environ.get('PATH', '')
# Add common Visual C++ 2022 runtime location if it exists.
possible_runtime = r"C:\Program Files\Microsoft Visual C++\2022\Redist\x64"
if os.path.isdir(possible_runtime):
    os.environ['PATH'] = possible_runtime + os.pathsep + os.environ['PATH']


# Also prepend the lib directory to PATH so the child kernel can locate DLLs.
torch_lib = os.environ.get("TORCH_LIB_ADDED")
if torch_lib:
    os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
workspace = os.path.abspath(os.path.dirname(__file__))
notebook_path = os.path.join(workspace, "C3_notebook.ipynb")
executed_path = os.path.join(workspace, "C3_executed_fixed.ipynb")

# Load the notebook
with open(notebook_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

# Execute with the custom kernel `py314`
ep = ExecutePreprocessor(timeout=None, kernel_name="py314")
print(f"[INFO] Executing notebook {notebook_path} using kernel 'py314' …")
ep.preprocess(nb, {'metadata': {'path': workspace}})

# Save executed notebook
with open(executed_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
print(f"[INFO] Saved executed notebook to {executed_path}")

# ---------------------------------------------------------------------------
# Extract relevant outputs (epoch losses and translation examples)
# ---------------------------------------------------------------------------
epoch_losses = []
translations = []
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    # Concatenate all output text (stream, stdout, etc.)
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream" and out.get("name") == "stdout":
            text = out.get("text", "")
            for line in text.splitlines():
                if "loss" in line.lower() and ("epoch" in line.lower() or "Loss" in line):
                    epoch_losses.append(line.strip())
                # Heuristic: translation demo lines often start with "EN:" or "FR:"
                if line.startswith("EN:") or line.startswith("FR:"):
                    translations.append(line.strip())
        # also handle "execute_result" with "text/plain"
        if out.get("output_type") == "execute_result":
            data = out.get("data", {})
            txt = data.get("text/plain", "")
            for line in txt.splitlines():
                if "loss" in line.lower() and ("epoch" in line.lower() or "Loss" in line):
                    epoch_losses.append(line.strip())
                if line.startswith("EN:") or line.startswith("FR:"):
                    translations.append(line.strip())

# Write a small JSON dump for later use (optional)
summary_path = os.path.join(workspace, "c3_execution_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({"epoch_losses": epoch_losses, "translations": translations}, f, indent=2)
print(f"[INFO] Extracted {len(epoch_losses)} loss lines and {len(translations)} translation lines.")

# End of script
