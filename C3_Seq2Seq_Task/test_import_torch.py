# test_import_torch.py
import os, sys
# add torch lib dir
for entry in sys.path:
    possible = os.path.join(entry, 'torch', 'lib')
    if os.path.isdir(possible):
        os.add_dll_directory(possible)
        break
import torch
print('torch version:', torch.__version__)
