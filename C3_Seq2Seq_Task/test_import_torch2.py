import os, sys
vc_runtime = r"C:\\Users\\okami\\AppData\\Local\\vc_redist_2022_x64"
if os.path.isdir(vc_runtime):
    os.add_dll_directory(vc_runtime)
    os.environ['PATH'] = vc_runtime + os.pathsep + os.environ.get('PATH','')
# add system32
system32 = r"C:\\Windows\\System32"
os.environ['PATH'] = system32 + os.pathsep + os.environ['PATH']
# add torch lib
for entry in sys.path:
    possible = os.path.join(entry, 'torch', 'lib')
    if os.path.isdir(possible):
        os.add_dll_directory(possible)
        os.environ['PATH'] = possible + os.pathsep + os.environ['PATH']
        break
import torch, json
print('torch version', torch.__version__)
