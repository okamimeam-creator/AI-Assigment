# run_with_full_vc.py
"""Helper that adds the full Visual C++ 2022 runtime to the DLL search path,
imports torch (verifying dependencies), and then runs the notebook wrapper
that executes C3_notebook.ipynb and writes C3_executed_fixed.ipynb.
"""
import os, sys, pathlib, subprocess

# 1️⃣ Path to the extracted VC 2022 runtime (contains all required DLLs)
vc_runtime = r"C:\Users\okami\AppData\Local\vc_redist_2022_x64"
if os.path.isdir(vc_runtime):
    # Add to DLL search path (Windows 10+ API)
    os.add_dll_directory(vc_runtime)
    # Prepend to PATH for any subprocesses (e.g., Jupyter kernel)
    os.environ["PATH"] = vc_runtime + os.pathsep + os.environ.get("PATH", "")
    print(f"[INFO] Added VC runtime directory: {vc_runtime}")
else:
    print(f"[ERROR] VC runtime directory not found: {vc_runtime}")
    sys.exit(1)

# 2️⃣ Ensure torch's own lib folder is also on the DLL path (already done in wrapper)
# We'll import torch now to verify that the DLL error is gone.
try:
    import torch
    print(f"[SUCCESS] torch imported, version: {torch.__version__}")
except Exception as e:
    print(f"[FAIL] torch import still failing: {e}")
    sys.exit(1)

# 3️⃣ Run the original notebook wrapper script
wrapper = r"C:\Users\okami\OneDrive\Desktop\ai report & assignment\AI101-ML-Assignment\C3_Seq2Seq_Task\run_c3_notebook_fixed.py"
# Use the same Python executable
ret = subprocess.run([sys.executable, wrapper])
if ret.returncode != 0:
    print(f"[ERROR] Wrapper script failed with exit code {ret.returncode}")
    sys.exit(ret.returncode)
else:
    print("[INFO] Wrapper finished successfully")
