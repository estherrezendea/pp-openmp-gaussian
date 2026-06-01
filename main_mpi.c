#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "gaussian.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 4) {
        if (rank == 0) printf("Uso correto: mpirun -np <processos> %s <imagem_entrada> <iteracoes> <kernel>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    char *input_filename = argv[1];
    int iterations = atoi(argv[2]);
    int kernel_size = atoi(argv[3]);

    int width = 0, height = 0;
    double *image_input = NULL;
    double *image_serial = NULL;
    double *output_serial = NULL;
    double *output_mpi = NULL;
    double serial_time = 0.0;
    double *final_serial_ptr = NULL;

    if (rank == 0) {
        image_input = carregar_imagem(input_filename, &width, &height);
        if (!image_input) MPI_Abort(MPI_COMM_WORLD, 1);

        if (height % size != 0) {
            printf("Erro: Imagem irregular (%dx%d). Use as imagens com resoluções fixas (1024, 2048, etc).\n", width, height);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        size_t total_pixels = (size_t)width * height;
        image_serial = malloc(total_pixels * sizeof(double));
        output_serial = malloc(total_pixels * sizeof(double));
        output_mpi = malloc(total_pixels * sizeof(double));

        copy_image(image_input, image_serial, width, height);

        double start_serial = MPI_Wtime();
        gaussian_serial(image_serial, output_serial, width, height, iterations, kernel_size);
        double end_serial = MPI_Wtime();
        serial_time = end_serial - start_serial;

        final_serial_ptr = (iterations % 2 == 0) ? image_serial : output_serial;

        printf("largura,altura,iteracoes,kernel,processos_mpi,tempo_serial,tempo_mpi,speedup,eficiencia,erro\n");
    }

    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start_mpi = MPI_Wtime();

    gaussian_mpi(image_input, output_mpi, width, height, iterations, kernel_size, rank, size);

    MPI_Barrier(MPI_COMM_WORLD);
    double end_mpi = MPI_Wtime();

    if (rank == 0) {
        double mpi_time = end_mpi - start_mpi;
        double speedup = serial_time / mpi_time;
        double efficiency = speedup / size;
        double error = max_error(final_serial_ptr, output_mpi, width, height);

        printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.12f\n",
               width, height, iterations, kernel_size, size,
               serial_time, mpi_time, speedup, efficiency, error);

        salvar_imagem("resultado_mpi.png", output_mpi, width, height);

        free(image_input);
        free(image_serial);
        free(output_serial);
        free(output_mpi);
    }

    MPI_Finalize();
    return 0;
}