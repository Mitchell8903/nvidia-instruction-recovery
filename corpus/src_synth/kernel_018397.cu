// task: Max pooling with cooperative groups, 2x2 kernel, half
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (float), output_data: pointer to output data (float)
// bounds: input_data size is width * height, must be at least 2x2 for each block
// launch: gridDim.x = (width + 1) / 2, blockDim.x = (height + 1) / 2

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    __shared__ float shared_mem[2][2];

    // Load data into shared memory
    long long linear_idx = ((long long)y * width + x) * 4;
    if (threadIdx.x < 2 && threadIdx.y < 2) {
        shared_mem[threadIdx.y][threadIdx.x] = input_data[linear_idx];
    }
    __syncthreads();

    // Max pooling
    float max_val = -__FLT_MAX__;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            max_val = fmaxf(max_val, shared_mem[i][j]);
        }
    }

    // Store result
    output_data[(y * blockDim.y + threadIdx.y) * width / 2 + (x * blockDim.x + threadIdx.x) + 1] = max_val;
}
