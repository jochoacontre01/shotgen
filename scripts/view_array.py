import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

if "--cli" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from shotgen.utils import resolve_cmap, setup_matplotlib_style

setup_matplotlib_style()

parser = argparse.ArgumentParser()
parser.add_argument("file", type=str, help="Numpy array to view")
parser.add_argument("--cli", action="store_true")
parser.add_argument("--savefig", action="store_true")
parser.add_argument("--cmap", type=str, default="viridis", help="Colormap to use for plotting (default: viridis)")
args = parser.parse_args()

filepath = args.file
if filepath is not None:
    datapath = Path(__file__).resolve().parents[1] / filepath
else:
    raise ValueError(
        "No data was passed to the script, pass it with view_array.py path/to/file.npy"
    )
data = np.load(datapath)

fig = plt.figure(figsize=(10, 5), dpi=150)
plt.imshow(data.T, aspect="auto", cmap=resolve_cmap(args.cmap, default="viridis"), origin="upper")
plt.tight_layout()
plt.colorbar()
plt.savefig("img.png", dpi=150)
if args.cli:
    plt.close(fig)
    subprocess.run(["chafa", "-w", "9", "img.png"], check=False)
else:
    plt.show()

if not args.savefig:
    subprocess.run(["rm", "img.png"], check=False)
