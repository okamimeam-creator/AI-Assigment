import os, sys
# Add VC runtime folder to DLL search path
vc_path = r"C:\Users\okami\AppData\Local\vc_redist_2022_x64"
os.add_dll_directory(vc_path)
os.environ['PATH'] = vc_path + os.pathsep + os.environ.get('PATH', '')
# Add system32 (core MSVC dlls)
os.add_dll_directory(r"C:\Windows\System32")
# Add torch's own lib directory (contains its own DLLs)
torch_lib = r"C:\Users\okami\AppData\Local\Programs\Python\Python314\Lib\site-packages\torch\lib"
os.add_dll_directory(torch_lib)
os.environ['PATH'] = torch_lib + os.pathsep + os.environ['PATH']
import torch
print('torch version', torch.__version__)