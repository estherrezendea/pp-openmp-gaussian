#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "gaussian.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

double* carregar_imagem(const char *filename, int *width, int *height) {
    int channels;
    unsigned char *img_data = stbi_load(filename, width, height, &channels, 1);

    if (img_data == NULL) {
        printf("Erro ao carregar a imagem: %s\n", filename);
        return NULL;
    }

    double *image_double = malloc((*width) * (*height) * sizeof(double));
    for (int i = 0; i < (*width) * (*height); i++) {
        image_double[i] = (double)img_data[i];
    }

    stbi_image_free(img_data);
    return image_double;
}

void salvar_imagem(const char *filename, double *image_double, int width, int height) {
    unsigned char *img_data = malloc(width * height * sizeof(unsigned char));

    for (int i = 0; i < width * height; i++) {
        double val = image_double[i];
        if (val > 255.0) val = 255.0;
        if (val < 0.0) val = 0.0;
        img_data[i] = (unsigned char)val;
    }

    stbi_write_png(filename, width, height, 1, img_data, width);
    free(img_data);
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
        if (diff > error) error = diff;
    }
    return error;
}