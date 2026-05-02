#include <stddef.h>
#include <omp.h>
#include "gaussian.h"

static void get_kernel(int kernel_size, double *kernel) {
    if (kernel_size == 3) {
        double k[9] = {
            1, 2, 1,
            2, 4, 2,
            1, 2, 1
        };

        for (int i = 0; i < 9; i++) {
            kernel[i] = k[i] / 16.0;
        }
    } else {
        double k[25] = {
            1,  4,  6,  4, 1,
            4, 16, 24, 16, 4,
            6, 24, 36, 24, 6,
            4, 16, 24, 16, 4,
            1,  4,  6,  4, 1
        };

        for (int i = 0; i < 25; i++) {
            kernel[i] = k[i] / 256.0;
        }
    }
}

void gaussian_omp(double *input, double *output, int width, int height, int iterations, int kernel_size, int threads) {
    int radius = kernel_size / 2;
    double kernel[25];

    get_kernel(kernel_size, kernel);
    omp_set_num_threads(threads);

    double *current = input;
    double *next = output;
    double *temp = NULL;

    for (int it = 0; it < iterations; it++) {
        #pragma omp parallel for schedule(static)
        for (int idx = 0; idx < width * height; idx++) {
            next[idx] = current[idx];
        }

        #pragma omp parallel for  schedule(runtime)
        for (int i = radius; i < height - radius; i++) {
            for (int j = radius; j < width - radius; j++) {
                double sum = 0.0;

                for (int ki = -radius; ki <= radius; ki++) {
                    for (int kj = -radius; kj <= radius; kj++) {
                        int image_index = (i + ki) * width + (j + kj);
                        int kernel_index = (ki + radius) * kernel_size + (kj + radius);
                        sum += current[image_index] * kernel[kernel_index];
                    }
                }

                next[i * width + j] = sum;
            }
        }

        temp = current;
        current = next;
        next = temp;
    }

    if (current != output) {
        #pragma omp parallel for schedule(dynamic)
        for (int idx = 0; idx < width * height; idx++) {
            output[idx] = current[idx];
        }
    }
}