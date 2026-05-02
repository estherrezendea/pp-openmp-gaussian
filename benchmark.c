#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "gaussian.h"

void initialize_image(double *image, int width, int height) {
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            image[i * width + j] = (double)((i * j + i + j) % 256);
        }
    }
}

void copy_image(double *src, double *dst, int width, int height) {
    for (int i = 0; i < width * height; i++) {
        dst[i] = src[i];
    }
}

double max_error(double *a, double *b, int width, int height) {
    double error = 0.0;

    for (int i = 0; i < width * height; i++) {
        double diff = fabs(a[i] - b[i]);

        if (diff > error) {
            error = diff;
        }
    }

    return error;
}