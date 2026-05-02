#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "gaussian.h"

int main(int argc, char **argv) {
    if (argc != 5) {
        printf("Uso: %s <largura> <altura> <iteracoes> <kernel 3 ou 5>\n", argv[0]);
        return 1;
    }

    int width = atoi(argv[1]);
    int height = atoi(argv[2]);
    int iterations = atoi(argv[3]);
    int kernel_size = atoi(argv[4]);

    if (kernel_size != 3 && kernel_size != 5) {
        printf("Erro: kernel deve ser 3 ou 5.\n");
        return 1;
    }

    int thread_tests[] = {1, 2, 4, 8, 16};
    int total_tests = 5;

    size_t total_pixels = (size_t)width * height;

    double *image_serial = malloc(total_pixels * sizeof(double));
    double *image_omp = malloc(total_pixels * sizeof(double));
    double *output_serial = malloc(total_pixels * sizeof(double));
    double *output_omp = malloc(total_pixels * sizeof(double));

    if (!image_serial || !image_omp || !output_serial || !output_omp) {
        printf("Erro ao alocar memória.\n");
        return 1;
    }

    initialize_image(image_serial, width, height);
    copy_image(image_serial, image_omp, width, height);

    double start_serial = omp_get_wtime();
    gaussian_serial(image_serial, output_serial, width, height, iterations, kernel_size);
    double end_serial = omp_get_wtime();

    double serial_time = end_serial - start_serial;

    printf("largura,altura,iteracoes,kernel,threads,tempo_serial,tempo_omp,speedup,eficiencia,erro\n");

    for (int t = 0; t < total_tests; t++) {
        int threads = thread_tests[t];

        initialize_image(image_omp, width, height);

        double start_omp = omp_get_wtime();
        gaussian_omp(image_omp, output_omp, width, height, iterations, kernel_size, threads);
        double end_omp = omp_get_wtime();

        double omp_time = end_omp - start_omp;
        double speedup = serial_time / omp_time;
        double efficiency = speedup / threads;
        double error = max_error(output_serial, output_omp, width, height);

        printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.12f\n",
               width,
               height,
               iterations,
               kernel_size,
               threads,
               serial_time,
               omp_time,
               speedup,
               efficiency,
               error);
    }

    free(image_serial);
    free(image_omp);
    free(output_serial);
    free(output_omp);

    return 0;
}