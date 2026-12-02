import argparse
import subprocess
import sys

import matplotlib

if "-c" in sys.argv or "--cli" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from shotgen.utils import resolve_cmap, setup_matplotlib_style


def main():
    setup_matplotlib_style()
    parser = argparse.ArgumentParser(description="Read and plot velocity model data.")
    parser.add_argument("-c", action="store_true", help="Display the image in the terminal using timg")
    parser.add_argument("--cmap", type=str, default="turbo", help="Colormap to use for plotting (default: turbo)")
    args = parser.parse_args()

    # Load data
    # Dimensions discovered: nx = 5395, nz = 1911
    nx, nz = 5395, 1911
    filename = "assets/vel_z6.25m_x12.5m_exact.bin"
    data = np.fromfile(filename, dtype=np.float32).reshape(nx, nz)

    # Plotting
    dx = 12.5
    dz = 6.25
    extent = (0, nx * dx, nz * dz, 0)

    fig = plt.figure(figsize=(10, 5), dpi=150)
    im = plt.imshow(data.T, extent=extent, cmap=resolve_cmap(args.cmap, default="turbo"), aspect="auto")
    plt.colorbar(im, label="Velocity (m/s)")
    plt.xlabel("X (m)")
    plt.ylabel("Depth Z (m)")
    plt.title("Velocity Model (Exact)")
    plt.tight_layout()

    if args.c:
        plt.savefig("image.png", dpi=150)
        plt.close(fig)
        subprocess.run(["timg", "image.png"], check=False)
        subprocess.run(["rm", "image.png"], check=False)
    else:
        plt.show()

if __name__ == "__main__":
    main()
