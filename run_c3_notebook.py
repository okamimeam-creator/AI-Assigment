import os, sys, subprocess
# Explicitly add torch lib directory to DLL search path
torch_lib_dir = r"C:\\Users\\okami\\AppData\\Local\\Programs\\Python\\Python314\\Lib\\site-packages\\torch\\lib"
if os.path.isdir(torch_lib_dir):
    os.add_dll_directory(torch_lib_dir)
    os.environ['PATH'] = torch_lib_dir + os.pathsep + os.environ.get('PATH','')
# Path to notebook
notebook_path = r"C:\\Users\\okami\\OneDrive\\Desktop\\ai report & assignment\\AI101-ML-Assignment\\C3_Seq2Seq_Task\\C3_notebook.ipynb"
# Execute nbconvert
cmd = [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--ExecutePreprocessor.timeout=300', '--inplace', notebook_path]
subprocess.check_call(cmd)
print('Notebook executed successfully')

