#ifndef GAUSSIAN_H
#define GAUSSIAN_H

void initialize_image(double *image, int width, int height);
void copy_image(double *src, double *dst, int width, int height);
void gaussian_serial(double *input, double *output, int width, int height, int iterations, int kernel_size);
void gaussian_omp(double *input, double *output, int width, int height, int iterations, int kernel_size, int threads);
double max_error(double *a, double *b, int width, int height);

#endif