"""Executes a notebook in place (outputs saved even if a cell fails). Usage: python run_notebook.py NB.ipynb"""
import sys, time, nbformat
from nbclient import NotebookClient
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
t0 = time.time()
try:
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
    print("OK", round(time.time() - t0), "s")
finally:
    nbformat.write(nb, path)
