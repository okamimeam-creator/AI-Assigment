# quick_torch_test.py
import os, sys, importlib.util, pathlib

# Locate torch lib directory
import os
# Ensure System32 is in the DLL search path (required for VC runtime DLLs)
system32_path = r'C:\Windows\System32'
os.add_dll_directory(system32_path)
print('[INFO] Added System32 DLL directory:', system32_path)
spec = importlib.util.find_spec('torch')
if spec is None or not spec.origin:
    print('[FAIL] torch not found')
    sys.exit(1)
torch_root = pathlib.Path(spec.origin).parent
lib_dir = torch_root / 'lib'
if lib_dir.is_dir():
    try:
        os.add_dll_directory(str(lib_dir))
        print('[INFO] Added dll directory:', lib_dir)
    except Exception as e:
        print('[WARN] add_dll_directory failed:', e)
    # Prepend to PATH
    os.environ['PATH'] = str(lib_dir) + os.pathsep + os.environ.get('PATH', '')
    print('[INFO] Updated PATH, first 200 chars:', os.environ['PATH'][:200])
else:
    print('[WARN] lib dir not found:', lib_dir)

# Attempt import
try:
    import torch
    print('[SUCCESS] torch version:', torch.__version__)
except Exception as e:
    print('[FAIL] torch import error:', e)
