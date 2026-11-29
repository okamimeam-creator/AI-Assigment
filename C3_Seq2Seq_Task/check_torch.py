# C3_Seq2Seq_Task/check_torch.py
import os, sys, glob

# 1️⃣ Remove any stray vcruntime140.dll that might be in the workspace
for dll in glob.glob(os.path.join(os.getcwd(), "vcruntime140.dll")):
    try:
        os.remove(dll)
        print("[INFO] Removed stray", dll)
    except PermissionError:
        print("[WARN] Could not delete", dll)

# 2️⃣ Locate the official Visual C++ 2022 runtime directory
possible_dirs = [
    r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC",
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC",
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC",
]
runtime_path = None
for base in possible_dirs:
    if not os.path.isdir(base):
        continue
    versions = sorted(os.listdir(base), reverse=True)
    if versions:
        candidate = os.path.join(base, versions[0], "x64")
        if os.path.isdir(candidate):
            runtime_path = candidate
            break

if runtime_path:
    os.add_dll_directory(runtime_path)
    print("[INFO] Added runtime path:", runtime_path)
else:
    print("[ERROR] Could not locate Visual C++ redistributable runtime folder.")

# 3️⃣ Try importing torch
try:
    import torch
    print("[SUCCESS] torch version:", torch.__version__)
except Exception as e:
    print("[FAIL] torch import error:", e)
