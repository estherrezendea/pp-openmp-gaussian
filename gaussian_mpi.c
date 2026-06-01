#include <mpi.h>
#include <stdlib.h>
#include "gaussian.h"

static void get_kernel(int kernel_size, double *kernel) {
    if (kernel_size == 3) {
        double k[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
        for (int i = 0; i < 9; i++) kernel[i] = k[i] / 16.0;
    } else {
        double k[25] = {
            1,  4,  6,  4, 1,
            4, 16, 24, 16, 4,
            6, 24, 36, 24, 6,
            4, 16, 24, 16, 4,
            1,  4,  6,  4, 1
        };
        for (int i = 0; i < 25; i++) kernel[i] = k[i] / 256.0;
    }
}

void gaussian_mpi(double *input, double *output, int width, int height, int iterations, int kernel_size, int rank, int size) {
    int radius = kernel_size / 2;
    double kernel[25];
    get_kernel(kernel_size, kernel);

    int local_height = height / size;
    int local_elements = local_height * width;
    int halo_elements = radius * width;

    double *current = calloc((local_height + 2 * radius) * width, sizeof(double));
    double *next = calloc((local_height + 2 * radius) * width, sizeof(double));

    if (!current || !next) MPI_Abort(MPI_COMM_WORLD, 1);

    MPI_Scatter(input, local_elements, MPI_DOUBLE,
                current + halo_elements, local_elements, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    for (int i = 0; i < (local_height + 2 * radius) * width; i++) {
        next[i] = current[i];
    }

    for (int it = 0; it < iterations; it++) {

        if (rank > 0) {
            MPI_Sendrecv(current + halo_elements, halo_elements, MPI_DOUBLE, rank - 1, 0,
                         current, halo_elements, MPI_DOUBLE, rank - 1, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        if (rank < size - 1) {
            MPI_Sendrecv(current + halo_elements + local_elements - halo_elements, halo_elements, MPI_DOUBLE, rank + 1, 1,
                         current + halo_elements + local_elements, halo_elements, MPI_DOUBLE, rank + 1, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        int start_row = (rank == 0) ? radius : 0;
        int end_row = (rank == size - 1) ? local_height - radius : local_height;

        for (int i = start_row; i < end_row; i++) {
            for (int j = radius; j < width - radius; j++) {
                double sum = 0.0;
                for (int ki = -radius; ki <= radius; ki++) {
                    for (int kj = -radius; kj <= radius; kj++) {
                        int local_i = i + radius + ki;
                        int local_j = j + kj;
                        int kernel_idx = (ki + radius) * kernel_size + (kj + radius);
                        sum += current[local_i * width + local_j] * kernel[kernel_idx];
                    }
                }
                next[(i + radius) * width + j] = sum;
            }
        }

        double *temp = current;
        current = next;
        next = temp;
    }

    MPI_Gather(current + halo_elements, local_elements, MPI_DOUBLE,
               output, local_elements, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    free(current);
    free(next);
}