#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define BLOCK_X 16
#define BLOCK_Y 16
#define MAX_RADIUS 2

#define CUDA_CHECK(call) do {
    cudaError_t err__ = (call);   
    if (err__ != cudaSuccess) {  
        std::fprintf(stderr, "Erro CUDA em %s:%d: %s\n",
                     __FILE__, __LINE__, cudaGetErrorString(err__));
        std::exit(EXIT_FAILURE);                                                  
    }                                                                              
} while (0)

__constant__ double c_kernel[25];

struct CudaTimes {
    float h2d_ms;
    float kernel_ms;
    float d2h_ms;
};

static double seconds_now() {
    using clock = std::chrono::steady_clock;
    static const auto origin = clock::now();
    return std::chrono::duration<double>(clock::now() - origin).count();
}

static void get_kernel(int kernel_size, double *kernel) {
    if (kernel_size == 3) {
        const double k[9] = {
            1, 2, 1,
            2, 4, 2,
            1, 2, 1
        };
        for (int i = 0; i < 9; ++i) kernel[i] = k[i] / 16.0;
    } else {
        const double k[25] = {
            1,  4,  6,  4, 1,
            4, 16, 24, 16, 4,
            6, 24, 36, 24, 6,
            4, 16, 24, 16, 4,
            1,  4,  6,  4, 1
        };
        for (int i = 0; i < 25; ++i) kernel[i] = k[i] / 256.0;
    }
}

static double *carregar_imagem(const char *filename, int *width, int *height) {
    int channels = 0;
    unsigned char *img_data = stbi_load(filename, width, height, &channels, 1);
    if (!img_data) {
        std::fprintf(stderr, "Erro ao carregar a imagem '%s': %s\n", filename,
                     stbi_failure_reason());
        return nullptr;
    }

    const size_t total_pixels = static_cast<size_t>(*width) * static_cast<size_t>(*height);
    double *image = static_cast<double *>(std::malloc(total_pixels * sizeof(double)));
    if (!image) {
        std::fprintf(stderr, "Erro ao alocar memoria para a imagem.\n");
        stbi_image_free(img_data);
        return nullptr;
    }

    for (size_t p = 0; p < total_pixels; ++p) image[p] = static_cast<double>(img_data[p]);
    stbi_image_free(img_data);
    return image;
}

static int salvar_imagem(const char *filename, const double *image, int width, int height) {
    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    unsigned char *img_data = static_cast<unsigned char *>(std::malloc(total_pixels));
    if (!img_data) return 0;

    for (size_t p = 0; p < total_pixels; ++p) {
        double value = image[p];
        if (value < 0.0) value = 0.0;
        if (value > 255.0) value = 255.0;
        img_data[p] = static_cast<unsigned char>(value);
    }

    const int ok = stbi_write_png(filename, width, height, 1, img_data, width);
    std::free(img_data);
    return ok;
}

static void copy_image(const double *src, double *dst, size_t total_pixels) {
    for (size_t p = 0; p < total_pixels; ++p) dst[p] = src[p];
}

static double max_error(const double *a, const double *b, size_t total_pixels) {
    double error = 0.0;
    for (size_t p = 0; p < total_pixels; ++p) {
        const double diff = std::fabs(a[p] - b[p]);
        if (diff > error) error = diff;
    }
    return error;
}

static void gaussian_serial(const double *input, double *output,
                            int width, int height, int iterations, int kernel_size) {
    const int radius = kernel_size / 2;
    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    double kernel[25];
    get_kernel(kernel_size, kernel);

    double *buffer_a = static_cast<double *>(std::malloc(total_pixels * sizeof(double)));
    double *buffer_b = static_cast<double *>(std::malloc(total_pixels * sizeof(double)));
    if (!buffer_a || !buffer_b) {
        std::fprintf(stderr, "Erro ao alocar buffers seriais.\n");
        std::free(buffer_a);
        std::free(buffer_b);
        std::exit(EXIT_FAILURE);
    }

    copy_image(input, buffer_a, total_pixels);
    double *current = buffer_a;
    double *next = buffer_b;

    for (int it = 0; it < iterations; ++it) {
        copy_image(current, next, total_pixels);
        for (int i = radius; i < height - radius; ++i) {
            for (int j = radius; j < width - radius; ++j) {
                double sum = 0.0;
                for (int ki = -radius; ki <= radius; ++ki) {
                    for (int kj = -radius; kj <= radius; ++kj) {
                        const int pixel_index = (i + ki) * width + (j + kj);
                        const int kernel_index = (ki + radius) * kernel_size + (kj + radius);
                        sum += current[pixel_index] * kernel[kernel_index];
                    }
                }
                next[i * width + j] = sum;
            }
        }
        double *tmp = current;
        current = next;
        next = tmp;
    }

    copy_image(current, output, total_pixels);
    std::free(buffer_a);
    std::free(buffer_b);
}


__global__ void gaussian_shared_kernel(const double *current, double *next,
                                       int width, int height, int kernel_size) {
    extern __shared__ double tile[];

    const int radius = kernel_size / 2;
    const int tile_width = blockDim.x + 2 * radius;
    const int tile_height = blockDim.y + 2 * radius;
    const int tile_elements = tile_width * tile_height;
    const int local_linear = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;

    const int origin_x = blockIdx.x * blockDim.x - radius;
    const int origin_y = blockIdx.y * blockDim.y - radius;

    for (int t = local_linear; t < tile_elements; t += threads_per_block) {
        const int local_y = t / tile_width;
        const int local_x = t % tile_width;
        const int global_x = origin_x + local_x;
        const int global_y = origin_y + local_y;

        if (global_x >= 0 && global_x < width && global_y >= 0 && global_y < height) {
            tile[t] = current[global_y * width + global_x];
        } else {
            tile[t] = 0.0;
        }
    }
    __syncthreads();

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= height || j >= width) return;

    const int output_index = i * width + j;
    if (i < radius || i >= height - radius || j < radius || j >= width - radius) {
        next[output_index] = current[output_index];
        return;
    }

    double sum = 0.0;
    const int center_y = threadIdx.y + radius;
    const int center_x = threadIdx.x + radius;
    for (int ki = -radius; ki <= radius; ++ki) {
        for (int kj = -radius; kj <= radius; ++kj) {
            const int tile_index = (center_y + ki) * tile_width + (center_x + kj);
            const int kernel_index = (ki + radius) * kernel_size + (kj + radius);
            sum += tile[tile_index] * c_kernel[kernel_index];
        }
    }
    next[output_index] = sum;
}

static void gaussian_cuda(const double *input, double *output,
                          int width, int height, int iterations, int kernel_size,
                          CudaTimes *times) {
    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t total_bytes = total_pixels * sizeof(double);
    double host_kernel[25];
    get_kernel(kernel_size, host_kernel);

    double *d_current = nullptr;
    double *d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_current, total_bytes));
    CUDA_CHECK(cudaMalloc(&d_next, total_bytes));
    CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, host_kernel,
                                  static_cast<size_t>(kernel_size * kernel_size) * sizeof(double)));

    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop, d2h_start, d2h_stop;
    CUDA_CHECK(cudaEventCreate(&h2d_start)); CUDA_CHECK(cudaEventCreate(&h2d_stop));
    CUDA_CHECK(cudaEventCreate(&kernel_start)); CUDA_CHECK(cudaEventCreate(&kernel_stop));
    CUDA_CHECK(cudaEventCreate(&d2h_start)); CUDA_CHECK(cudaEventCreate(&d2h_stop));

    CUDA_CHECK(cudaEventRecord(h2d_start));
    CUDA_CHECK(cudaMemcpy(d_current, input, total_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(h2d_stop));
    CUDA_CHECK(cudaEventSynchronize(h2d_stop));
    CUDA_CHECK(cudaEventElapsedTime(&times->h2d_ms, h2d_start, h2d_stop));

    const dim3 threads(BLOCK_X, BLOCK_Y);
    const dim3 blocks((width + BLOCK_X - 1) / BLOCK_X,
                      (height + BLOCK_Y - 1) / BLOCK_Y);
    const int radius = kernel_size / 2;
    const size_t shared_bytes = static_cast<size_t>(BLOCK_X + 2 * radius) *
                                static_cast<size_t>(BLOCK_Y + 2 * radius) * sizeof(double);

    CUDA_CHECK(cudaEventRecord(kernel_start));
    for (int it = 0; it < iterations; ++it) {
        gaussian_shared_kernel<<<blocks, threads, shared_bytes>>>(d_current, d_next,
                                                                    width, height, kernel_size);
        CUDA_CHECK(cudaGetLastError());
        double *tmp = d_current;
        d_current = d_next;
        d_next = tmp;
    }
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));
    CUDA_CHECK(cudaEventElapsedTime(&times->kernel_ms, kernel_start, kernel_stop));

    CUDA_CHECK(cudaEventRecord(d2h_start));
    CUDA_CHECK(cudaMemcpy(output, d_current, total_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(d2h_stop));
    CUDA_CHECK(cudaEventSynchronize(d2h_stop));
    CUDA_CHECK(cudaEventElapsedTime(&times->d2h_ms, d2h_start, d2h_stop));

    CUDA_CHECK(cudaEventDestroy(h2d_start)); CUDA_CHECK(cudaEventDestroy(h2d_stop));
    CUDA_CHECK(cudaEventDestroy(kernel_start)); CUDA_CHECK(cudaEventDestroy(kernel_stop));
    CUDA_CHECK(cudaEventDestroy(d2h_start)); CUDA_CHECK(cudaEventDestroy(d2h_stop));
    CUDA_CHECK(cudaFree(d_current));
    CUDA_CHECK(cudaFree(d_next));
}

static void print_device_info() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("gpu_nome=%s\n", prop.name);
    std::printf("gpu_compute_capability=%d.%d\n", prop.major, prop.minor);
    std::printf("gpu_sms=%d\n", prop.multiProcessorCount);
    std::printf("gpu_memoria_global_mib=%.0f\n", prop.totalGlobalMem / (1024.0 * 1024.0));
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        std::printf("Uso: %s <imagem_entrada> <iteracoes> <kernel 3 ou 5> [imagem_saida]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *input_filename = argv[1];
    const int iterations = std::atoi(argv[2]);
    const int kernel_size = std::atoi(argv[3]);
    const char *output_filename = argc == 5 ? argv[4] : "resultado_cuda.png";

    if (iterations < 0 || (kernel_size != 3 && kernel_size != 5)) {
        std::fprintf(stderr, "Parametros invalidos: iteracoes >= 0 e kernel igual a 3 ou 5.\n");
        return EXIT_FAILURE;
    }

    int width = 0, height = 0;
    double *input = carregar_imagem(input_filename, &width, &height);
    if (!input) return EXIT_FAILURE;

    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    double *output_serial = static_cast<double *>(std::malloc(total_pixels * sizeof(double)));
    double *output_cuda = static_cast<double *>(std::malloc(total_pixels * sizeof(double)));
    if (!output_serial || !output_cuda) {
        std::fprintf(stderr, "Erro ao alocar buffers de saida.\n");
        std::free(input); std::free(output_serial); std::free(output_cuda);
        return EXIT_FAILURE;
    }

    print_device_info();

    const double serial_start = seconds_now();
    gaussian_serial(input, output_serial, width, height, iterations, kernel_size);
    const double serial_time = seconds_now() - serial_start;

    CudaTimes cuda_times{};
    const double cuda_total_start = seconds_now();
    gaussian_cuda(input, output_cuda, width, height, iterations, kernel_size, &cuda_times);
    const double cuda_total_time = seconds_now() - cuda_total_start;

    const double error = max_error(output_serial, output_cuda, total_pixels);
    const double kernel_seconds = cuda_times.kernel_ms / 1000.0;
    const double speedup_total = cuda_total_time > 0.0 ? serial_time / cuda_total_time : 0.0;
    const double speedup_kernel = kernel_seconds > 0.0 ? serial_time / kernel_seconds : 0.0;

    if (!salvar_imagem(output_filename, output_cuda, width, height)) {
        std::fprintf(stderr, "Erro ao salvar a imagem de saida.\n");
        std::free(input); std::free(output_serial); std::free(output_cuda);
        return EXIT_FAILURE;
    }

    std::printf("largura,altura,iteracoes,kernel,bloco_x,bloco_y,tempo_serial_s,tempo_cuda_total_s,tempo_h2d_ms,tempo_kernel_ms,tempo_d2h_ms,speedup_total,speedup_kernel,erro_maximo,saida\n");
    std::printf("%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.3f,%.3f,%.6f,%.6f,%.12f,%s\n",
                width, height, iterations, kernel_size, BLOCK_X, BLOCK_Y,
                serial_time, cuda_total_time, cuda_times.h2d_ms, cuda_times.kernel_ms,
                cuda_times.d2h_ms, speedup_total, speedup_kernel, error, output_filename);

    std::free(input);
    std::free(output_serial);
    std::free(output_cuda);
    return EXIT_SUCCESS;
}
