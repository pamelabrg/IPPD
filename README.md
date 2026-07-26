# Trabalho 2 — IPPD: Difusão de Calor 2D com MPI + OpenMP

Simulação de difusão de calor em um domínio 2D (equação do calor pelo método
explícito de diferenças finitas), com bordas fixas (Dirichlet) e um foco de
calor inicial no centro da malha.

- **MPI**: o domínio é dividido em faixas de linhas, uma por processo. A
  cada passo, os processos trocam as linhas de fronteira com os vizinhos
  (halo exchange) usando `MPI_Sendrecv`.
- **OpenMP**: dentro de cada processo, o cálculo das linhas locais é
  paralelizado com `#pragma omp parallel for`.

Como os processos MPI podem rodar em máquinas sem disco compartilhado, só o
processo 0 lê e escreve arquivo. Ele distribui a malha para os outros via
`MPI_Scatterv` e recolhe o resultado com `MPI_Gatherv` no final.

## Formato do arquivo (entrada e saída)

```
NX NY
NSTEPS
ALPHA DT DX
<NY linhas, cada uma com NX floats>   (grade, linha 0 = topo)
```

`ALPHA` é a difusividade térmica, `DT` o passo de tempo, `DX` o passo
espacial. Para o esquema ser estável, `ALPHA*DT/DX² ≤ 0.25` (o gerador de
entrada avisa se isso for violado).

## Build

Requer `mpicc` com suporte a OpenMP:

```
make
```

## Gerar entrada de teste

```
python3 tools/gen_input.py --nx 200 --ny 200 --nsteps 2000 -o data/input.txt
```

## Rodar

```
./run.sh 4 2 200 200 2000
# 4 processos MPI x 2 threads OpenMP, malha 200x200, 2000 passos
```

Ou manualmente:

```
export OMP_NUM_THREADS=2
mpirun -np 4 ./heat2d data/input.txt results/output.txt
```

Para rodar em vários nós, usar hostfile:

```
mpirun --hostfile hosts.txt -np <P> ./heat2d data/input.txt results/output.txt
```

## Visualizar o resultado

```
python3 tools/plot_output.py results/output.txt
```

Gera `results/output.png` com o mapa de calor final.

## Estrutura

```
src/heat2d.c          programa MPI + OpenMP
tools/gen_input.py    gera a malha de entrada
tools/plot_output.py  gera o heatmap da saída
data/                 arquivos de entrada
results/              saídas da simulação
Makefile
run.sh                gera entrada + compila + roda
```

## Grupo

- Pamela
