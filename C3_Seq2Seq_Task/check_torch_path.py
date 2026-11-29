# C3_Seq2Seq_Task/check_torch_path.py
import os, sys, importlib.util, pathlib

# Locate torch lib directory
spec = importlib.util.find_spec('torch')
if spec is None or not spec.origin:
    print('[FAIL] torch not found in site‑packages')
    sys.exit(1)
torch_root = pathlib.Path(spec.origin).parent  # .../site-packages/torch
lib_dir = torch_root / 'lib'
if lib_dir.is_dir():
    # Prepend to PATH so Windows can find dependent DLLs
    os.environ['PATH'] = str(lib_dir) + os.pathsep + os.environ.get('PATH', '')
    print('[INFO] Added to PATH:', lib_dir)
else:
    print('[WARN] No torch/lib directory found')

# Now import torch
try:
    import torch
    print('[SUCCESS] torch version:', torch.__version__)
except Exception as e:
    print('[FAIL] torch import error:', e)
