import torch, os, pathlib, sys
lib_path = pathlib.Path(torch.__file__).parent / 'lib'
print('torch lib path:', lib_path)
if lib_path.is_dir():
    for f in lib_path.iterdir():
        print(f.name)
else:
    print('lib folder not found')