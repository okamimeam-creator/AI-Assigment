import json, os
nb_path = r"C:\\Users\\okami\\OneDrive\\Desktop\\ai report & assignment\\AI101-ML-Assignment\\C3_Seq2Seq_Task\\C3_notebook.ipynb"
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)
# create a new code cell to set torch lib path
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": [
        "import os, sys\n",
        "torch_lib = r'C:\\Users\\okami\\AppData\\Local\\Programs\\Python\\Python314\\Lib\\site-packages\\torch\\lib'\n",
        "if os.path.isdir(torch_lib):\n",
        "    os.add_dll_directory(torch_lib)\n",
        "    os.environ['PATH'] = torch_lib + os.pathsep + os.environ.get('PATH', '')\n"
    ],
    "outputs": [],
    "execution_count": None
}
# Insert at beginning of cells list
nb.setdefault('cells', []).insert(0, cell)
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print('Patched notebook')

