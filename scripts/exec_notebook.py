"""Execute FINAL_BRAIN_MRI_ML_PROJECT.ipynb in place with nbclient."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

nb_path = Path("FINAL_BRAIN_MRI_ML_PROJECT.ipynb")
nb = nbformat.read(nb_path, as_version=4)
client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                        resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, nb_path)
print("notebook executed and saved in place")
