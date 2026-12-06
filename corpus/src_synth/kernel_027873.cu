// task: Partitioned convolution - complex multiplication (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* output, int width, int height, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_input[32][32];
    __shared__ float shared_kernel[32][32];

    int row_start = max(0, y - kernel_size / 2);
    int col_start = max(0, x - kernel_size / 2);

    for (int i = 0; i < kernel_size; ++i) {
        if (y - kernel_size / 2 + i >= height || x - kernel_size / 2 + i >= width) {
            shared_input[i][x - col_start] = 0.0f;
        } else {
            shared_input[i][x - col_start] = input[(y - kernel_size / 2 + i) * width + (x - kernel_size / 2 + i)];
        }
    }

    for (int i = 0; i < kernel_size; ++i) {
        if (x - kernel_size / 2 + i >= width || y - kernel_size / 2 + i >= height) {
            shared_kernel[i][y - row_start] = 0.0f;
        } else {
            shared_kernel[i][y - row_start] = kernel[(i * kernel_size) + (x - col_start)];
        }
    }

    __syncthreads();

    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            // WAW race injected here
            output[y * width + x] += shared_input[i][x - col_start + j] * shared_kernel[j][y - row_start];
            sum_imag -= shared_input[i][x - col_start + j] * shared_kernel[j][y - row_start];
        }
    }

    __syncthreads();

    atomicAdd(output, sum_real);
}
