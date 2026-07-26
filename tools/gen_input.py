#!/usr/bin/env python3
"""Gera o arquivo de entrada para o simulador de difusao de calor 2D.

Formato do arquivo de saida (texto):
    linha 1: NX NY
    linha 2: NSTEPS
    linha 3: ALPHA DT DX
    linhas seguintes: NY linhas com NX floats cada (grade inicial, linha 0 = topo)

A borda da grade (linha/coluna 0 e linha/coluna final) e tratada como condicao
de contorno de Dirichlet fixa pelo simulador; o valor de fundo ("cold") e
escrito tambem nas bordas para deixar isso explicito no arquivo.
"""
import argparse
import math


def build_grid(nx, ny, cold, hot, hot_radius_frac):
    cx, cy = nx / 2.0, ny / 2.0
    radius = hot_radius_frac * min(nx, ny)
    grid = []
    for j in range(ny):
        row = []
        for i in range(nx):
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                row.append(cold)
                continue
            dist = math.hypot(i - cx, j - cy)
            row.append(hot if dist <= radius else cold)
        grid.append(row)
    return grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=200, help="colunas da malha")
    p.add_argument("--ny", type=int, default=200, help="linhas da malha")
    p.add_argument("--nsteps", type=int, default=2000, help="passos de tempo")
    p.add_argument("--alpha", type=float, default=0.2, help="difusividade termica")
    p.add_argument("--dt", type=float, default=0.1, help="passo de tempo")
    p.add_argument("--dx", type=float, default=1.0, help="passo espacial")
    p.add_argument("--cold", type=float, default=0.0, help="temperatura de fundo/contorno")
    p.add_argument("--hot", type=float, default=100.0, help="temperatura do foco de calor central")
    p.add_argument("--hot-radius-frac", type=float, default=0.15,
                    help="raio do foco de calor, como fracao de min(nx,ny)")
    p.add_argument("-o", "--out", default="data/input.txt", help="arquivo de saida")
    args = p.parse_args()

    r = args.alpha * args.dt / (args.dx ** 2)
    if r > 0.25:
        print(f"AVISO: r = alpha*dt/dx^2 = {r:.4f} > 0.25 -> esquema explicito pode ser instavel "
              f"(reduza dt ou alpha, ou aumente dx)")

    grid = build_grid(args.nx, args.ny, args.cold, args.hot, args.hot_radius_frac)

    with open(args.out, "w") as f:
        f.write(f"{args.nx} {args.ny}\n")
        f.write(f"{args.nsteps}\n")
        f.write(f"{args.alpha} {args.dt} {args.dx}\n")
        for row in grid:
            f.write(" ".join(f"{v:.6f}" for v in row))
            f.write("\n")

    print(f"Escrito {args.out}: {args.nx}x{args.ny}, {args.nsteps} passos, r={r:.4f}")


if __name__ == "__main__":
    main()
