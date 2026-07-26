# Trabalho 2 — IPPD: Difusão de Calor 2D com MPI + OpenMP

## Problema

Simulação de difusão de calor em um domínio 2D (equação do calor, esquema
explícito de diferenças finitas de 5 pontos), com condições de contorno de
Dirichlet fixas nas bordas da malha e um foco de calor inicial no centro.

- **MPI**: decomposição espacial do domínio em faixas horizontais de linhas
  contíguas, uma faixa por processo. A cada passo de tempo, os processos
  trocam as linhas de fronteira ("halo exchange") com seus vizinhos via
  `MPI_Sendrecv`.
- **OpenMP**: dentro de cada processo, o laço sobre as linhas locais do
  stencil é paralelizado com `#pragma omp parallel for`.

## Arquivos e o problema do disco não compartilhado

A VM que executa os processos MPI não compartilha disco entre os nós, então
o programa foi desenhado para que **somente o rank 0 toque o disco**:

- Rank 0 lê o arquivo de entrada inteiro (malha, dimensões, parâmetros) e
  distribui as fatias da malha para os demais ranks via `MPI_Scatterv`
  (comunicação de rede, não arquivo).
- Ao final da simulação, rank 0 recolhe os resultados de todos os ranks via
  `MPI_Gatherv` e é o único que escreve o arquivo de saída.

Assim, mesmo rodando em nós que não enxergam o mesmo sistema de arquivos, o
programa funciona corretamente — os demais ranks nunca fazem `fopen` no
arquivo de entrada/saída.

## Formato do arquivo (entrada e saída)

```
NX NY
NSTEPS
ALPHA DT DX
<NY linhas, cada uma com NX floats>   ← grade (linha 0 = topo)
```

`ALPHA` é a difusividade térmica, `DT` o passo de tempo, `DX` o passo
espacial. Para estabilidade do esquema explícito é preciso
`r = ALPHA*DT/DX² ≤ 0.25`; o gerador de entrada avisa se isso for violado.

## Build

Requer `mpicc` (OpenMPI ou MPICH) com suporte a OpenMP:

```
make
```

## Gerar uma entrada de teste

```
python3 tools/gen_input.py --nx 200 --ny 200 --nsteps 2000 -o data/input.txt
```

## Rodar localmente (teste rápido)

```
./run.sh 4 2 200 200 2000
# = 4 processos MPI x 2 threads OpenMP, malha 200x200, 2000 passos
```

Ou manualmente:

```
export OMP_NUM_THREADS=2
mpirun -np 4 ./heat2d data/input.txt results/output.txt
```

## Visualizar o resultado

```
python3 tools/plot_output.py results/output.txt
```

Gera `results/output.png` com o mapa de calor final.

## Validação

Rodando a mesma entrada com 1, 2, 3, 5 e 8 processos MPI (mesmo número de
threads OpenMP) o resultado final é bit-a-bit idêntico em todos os casos —
confirma que a decomposição de domínio e o halo exchange estão corretos.

Números de tempo de execução coletados em máquina de desenvolvimento local
(ambiente virtualizado/compartilhado) não são representativos de
desempenho — para números de speedup/escalabilidade, medir no cluster
Xivoco de fato.

## Rodar no cluster Xivoco

1. Copie o binário `heat2d` (ou os fontes + `make`) e o arquivo de entrada
   **apenas para o nó onde o rank 0 vai rodar** — os demais nós não
   precisam do arquivo de entrada, pois recebem os dados via MPI.
2. Configure o hostfile do cluster (ex. `hosts.txt`) com os nós/slots
   disponíveis.
3. Execute:
   ```
   mpirun --hostfile hosts.txt -np <P> ./heat2d data/input.txt results/output.txt
   ```
4. Recolha `results/output.txt` do nó do rank 0 (ele é o único que grava o
   arquivo).

Ajuste `--hostfile`/`-np` conforme a configuração real do Xivoco.

## Estrutura

```
src/heat2d.c        programa MPI+OpenMP
tools/gen_input.py  gerador da malha de entrada
tools/plot_output.py visualização (heatmap PNG) da saída
data/               arquivos de entrada gerados
results/            saídas da simulação
Makefile
run.sh              atalho para gerar entrada + compilar + rodar localmente
```

## Grupo

- Pamela (pamela.bds@inf.ufpel.edu.br)
<!-- adicionar demais integrantes do grupo aqui -->

## Observação sobre o prazo

A descrição indica vencimento em 24/07/2026; verificar com o professor a
situação de entrega antes da submissão final no formulário.
