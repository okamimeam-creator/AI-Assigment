import os, sys
# Add torch lib directory before importing torch to ensure DLLs are found
torch_dir = os.path.join(sys.exec_prefix, 'Lib', 'site-packages', 'torch')
lib_dir = os.path.join(torch_dir, 'lib')
if os.path.isdir(lib_dir):
    os.add_dll_directory(lib_dir)
    os.environ['PATH'] = lib_dir + os.pathsep + os.environ.get('PATH','')
import torch
print('torch version', torch.__version__)
