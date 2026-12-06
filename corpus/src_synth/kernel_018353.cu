// task: Direct Conv with warp-level accumulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *kernel, float *output, int input_width, int input_height, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= input_width || y >= input_height) return;

    float acc = 0.0f;
    for (int ky = -kernel_size / 2; ky <= kernel_size / 2; ++ky) {
        for (int kx = -kernel_size / 2; kx <= kernel_size / 2; ++kx) {
            int idx_i = y + ky * input_width + x + kx;
            if (idx_i >= 0 && idx_i < input_width * input_height) {
                acc += input[idx_i] * kernel[(ky + kernel_size / 2) * kernel_size + kx + kernel_size / 2];
            }
        }
    }

    output[y * input_width + x] = acc; // Removed __syncthreads() to introduce WAR data race
}
