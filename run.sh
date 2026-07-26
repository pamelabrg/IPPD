#!/usr/bin/env bash
# Exemplo de execucao local: gera entrada, compila e roda com N processos MPI
# e M threads OpenMP por processo.
#
# Uso: ./run.sh [NPROCS] [NTHREADS] [NX] [NY] [NSTEPS]
set -euo pipefail
cd "$(dirname "$0")"

NPROCS=${1:-4}
NTHREADS=${2:-2}
NX=${3:-200}
NY=${4:-200}
NSTEPS=${5:-2000}

make -s

python3 tools/gen_input.py --nx "$NX" --ny "$NY" --nsteps "$NSTEPS" -o data/input.txt

export OMP_NUM_THREADS=$NTHREADS
mpirun --oversubscribe -np "$NPROCS" ./heat2d data/input.txt results/output.txt

echo "Saida em results/output.txt"
