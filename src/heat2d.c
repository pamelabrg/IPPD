/*
 * Simulacao de difusao de calor 2D (equacao do calor explicita, 5 pontos)
 * paralelizada com MPI (decomposicao de dominio por faixas de linhas,
 * halo exchange entre processos vizinhos) + OpenMP (paralelizacao do
 * stencil dentro do subdominio de cada processo).
 *
 * I/O: apenas o rank 0 abre o arquivo de entrada e o de saida. Os demais
 * ranks nunca tocam o disco -- recebem sua fatia da malha via
 * MPI_Scatterv e devolvem o resultado via MPI_Gatherv. Isso contorna o
 * problema de a VM MPI nao compartilhar disco entre os nos: se cada
 * processo tentasse abrir o mesmo arquivo local, so o(s) no(s) onde o
 * arquivo de fato existe conseguiria(m) le-lo.
 *
 * Formato do arquivo de entrada:
 *   NX NY
 *   NSTEPS
 *   ALPHA DT DX
 *   NY linhas com NX floats cada (grade inicial; linha 0 = topo)
 *
 * A borda da grade (linha/coluna 0 e ultima linha/coluna) e condicao de
 * contorno de Dirichlet fixa (nao e atualizada pelo stencil).
 *
 * Uso:
 *   mpirun -np P ./heat2d entrada.txt saida.txt [nsteps_override]
 */
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static double *alloc_grid(int nx, int ny) {
    double *g = malloc((size_t) nx * ny * sizeof(double));
    if (!g) { fprintf(stderr, "falha ao alocar grade %dx%d\n", nx, ny); MPI_Abort(MPI_COMM_WORLD, 1); }
    return g;
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "uso: %s entrada.txt saida.txt [nsteps_override]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int nx = 0, ny = 0, nsteps = 0;
    double alpha = 0, dt = 0, dx = 0;
    double *full_grid = NULL;

    if (rank == 0) {
        FILE *fp = fopen(argv[1], "r");
        if (!fp) { fprintf(stderr, "nao foi possivel abrir %s\n", argv[1]); MPI_Abort(MPI_COMM_WORLD, 1); }
        if (fscanf(fp, "%d %d", &nx, &ny) != 2 ||
            fscanf(fp, "%d", &nsteps) != 1 ||
            fscanf(fp, "%lf %lf %lf", &alpha, &dt, &dx) != 3) {
            fprintf(stderr, "cabecalho invalido em %s\n", argv[1]); MPI_Abort(MPI_COMM_WORLD, 1);
        }
        full_grid = alloc_grid(nx, ny);
        for (int i = 0; i < nx * ny; i++) {
            if (fscanf(fp, "%lf", &full_grid[i]) != 1) {
                fprintf(stderr, "arquivo de entrada truncado (esperava %d valores)\n", nx * ny);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        fclose(fp);
        if (argc >= 4) nsteps = atoi(argv[3]);
        if (ny < size) {
            fprintf(stderr, "NY (%d) precisa ser >= numero de processos MPI (%d)\n", ny, size);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    /* todo o resto do trabalho so conhece nx/ny/nsteps/alpha/dt/dx via broadcast,
       nunca lendo o arquivo diretamente -- so o rank 0 tocou o disco ate aqui */
    MPI_Bcast(&nx, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&ny, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nsteps, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&alpha, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dt, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dx, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double r = alpha * dt / (dx * dx);
    if (rank == 0 && r > 0.25)
        fprintf(stderr, "aviso: r=%.4f > 0.25, esquema explicito pode divergir\n", r);

    /* distribuicao de linhas entre os ranks (blocos contiguos, tamanhos o mais
       equilibrados possivel) */
    int base = ny / size, rem = ny % size;
    int *rows = malloc(size * sizeof(int));
    int *row_displs = malloc(size * sizeof(int));
    int acc = 0;
    for (int p = 0; p < size; p++) {
        rows[p] = base + (p < rem ? 1 : 0);
        row_displs[p] = acc;
        acc += rows[p];
    }
    int local_ny = rows[rank];

    int *sendcounts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    for (int p = 0; p < size; p++) {
        sendcounts[p] = rows[p] * nx;
        displs[p] = row_displs[p] * nx;
    }

    /* buffers locais com 1 linha de halo em cima e embaixo */
    size_t local_elems = (size_t)(local_ny + 2) * nx;
    double *buf_a = alloc_grid(nx, local_ny + 2);
    double *buf_b = alloc_grid(nx, local_ny + 2);
    for (size_t i = 0; i < local_elems; i++) buf_a[i] = 0.0;

    MPI_Scatterv(full_grid, sendcounts, displs, MPI_DOUBLE,
                 buf_a + (size_t)nx, local_ny * nx, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;
    int start_row = row_displs[rank]; /* primeira linha global deste rank */

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    double *cur = buf_a, *next = buf_b;
    for (int step = 0; step < nsteps; step++) {
        /* halo exchange: troca a linha de cima e a linha de baixo com os vizinhos */
        MPI_Sendrecv(cur + (size_t)1 * nx, nx, MPI_DOUBLE, up, 0,
                     cur + (size_t)(local_ny + 1) * nx, nx, MPI_DOUBLE, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(cur + (size_t)local_ny * nx, nx, MPI_DOUBLE, down, 1,
                     cur + (size_t)0 * nx, nx, MPI_DOUBLE, up, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        #pragma omp parallel for schedule(static)
        for (int li = 1; li <= local_ny; li++) {
            int g = start_row + li - 1; /* linha global correspondente */
            double *row_cur = cur + (size_t)li * nx;
            double *row_new = next + (size_t)li * nx;
            if (g == 0 || g == ny - 1) {
                for (int j = 0; j < nx; j++) row_new[j] = row_cur[j];
                continue;
            }
            double *row_up = cur + (size_t)(li - 1) * nx;
            double *row_down = cur + (size_t)(li + 1) * nx;
            row_new[0] = row_cur[0];
            row_new[nx - 1] = row_cur[nx - 1];
            for (int j = 1; j < nx - 1; j++) {
                row_new[j] = row_cur[j] + r * (row_up[j] + row_down[j] +
                                                row_cur[j - 1] + row_cur[j + 1] -
                                                4.0 * row_cur[j]);
            }
        }

        double *tmp = cur; cur = next; next = tmp;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - t0;

    MPI_Gatherv(cur + (size_t)nx, local_ny * nx, MPI_DOUBLE,
                full_grid, sendcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        FILE *fp = fopen(argv[2], "w");
        if (!fp) { fprintf(stderr, "nao foi possivel criar %s\n", argv[2]); MPI_Abort(MPI_COMM_WORLD, 1); }
        fprintf(fp, "%d %d\n", nx, ny);
        fprintf(fp, "%d\n", nsteps);
        fprintf(fp, "%.10g %.10g %.10g\n", alpha, dt, dx);
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++)
                fprintf(fp, "%.6f%c", full_grid[(size_t) j * nx + i], (i == nx - 1) ? '\n' : ' ');
        }
        fclose(fp);

        int nthreads = 1;
        #pragma omp parallel
        {
            #pragma omp master
            nthreads = omp_get_num_threads();
        }
        printf("OK: %dx%d, %d passos, %d processos MPI x %d threads OpenMP, tempo=%.4fs -> %s\n",
               nx, ny, nsteps, size, nthreads, elapsed, argv[2]);
    }

    free(buf_a); free(buf_b);
    free(rows); free(row_displs); free(sendcounts); free(displs);
    if (full_grid) free(full_grid);

    MPI_Finalize();
    return 0;
}
