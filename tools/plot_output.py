#!/usr/bin/env python3
"""Le um arquivo de saida do heat2d (mesmo formato do arquivo de entrada) e
salva uma imagem PNG com o mapa de temperaturas."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_grid(path):
    with open(path) as f:
        nx, ny = map(int, f.readline().split())
        nsteps = int(f.readline())
        alpha, dt, dx = map(float, f.readline().split())
        grid = np.loadtxt(f, max_rows=ny)
    return grid.reshape(ny, nx), nsteps, alpha, dt, dx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("infile")
    p.add_argument("-o", "--out", default=None)
    args = p.parse_args()
    out = args.out or (args.infile.rsplit(".", 1)[0] + ".png")

    grid, nsteps, alpha, dt, dx = load_grid(args.infile)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(grid, cmap="inferno", origin="upper")
    plt.colorbar(im, label="Temperatura")
    plt.title(f"Difusao de calor 2D — {nsteps} passos (alpha={alpha}, dt={dt}, dx={dx})")
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"Imagem salva em {out}")


if __name__ == "__main__":
    main()
