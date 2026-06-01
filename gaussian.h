#ifndef GAUSSIAN_H
#define GAUSSIAN_H

void initialize_image(double *image, int width, int height);
void copy_image(double *src, double *dst, int width, int height);
void gaussian_serial(double *input, double *output, int width, int height, int iterations, int kernel_size);
void gaussian_omp(double *input, double *output, int width, int height, int iterations, int kernel_size, int threads);
void gaussian_mpi(double *input, double *output, int width, int height, int iterations, int kernel_size, int rank, int size);
double max_error(double *a, double *b, int width, int height);
double* carregar_imagem(const char *filename, int *width, int *height);
void salvar_imagem(const char *filename, double *image_double, int width, int height);
#endif