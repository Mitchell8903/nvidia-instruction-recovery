// task: 2D inverse Db4 DWT separable convolution for rows (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for global memory access
    if (x >= width || y >= height) {
        return;
    }

    __shared__ float s_input[16][16];
    __shared__ float s_output[16][16];

    // Load data into shared memory
    s_input[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    // Row-wise inverse Db4 DWT separable convolution
    int half_width = width / 2;
    for (int i = 0; i < half_width; ++i) {
        float a1 = s_input[threadIdx.y][threadIdx.x * 2];
        float b1 = s_input[threadIdx.y][threadIdx.x * 2 + 1];

        // Inverse Db4 DWT
        float c1 = (a1 - b1) * 0.5f;
        float d1 = (a1 + b1) * 0.5f;

        // Store intermediate results in shared memory (WAW race)
        s_output[threadIdx.y][threadIdx.x] = a1;
        s_output[threadIdx.y][threadIdx.x + half_width] = c1; // WAW
        __syncthreads();

        // Load next pair of elements
        a1 = s_input[threadIdx.y][threadIdx.x * 2];
        b1 = s_input[threadIdx.y][threadIdx.x * 2 + 1];

        // Inverse Db4 DWT
        c1 = (a1 - b1) * 0.5f;
        d1 = (a1 + b1) * 0.5f;

        // Store intermediate results in shared memory (WAW race)
        s_output[threadIdx.y][threadIdx.x] = a1; // WAW
        s_output[threadIdx.y][threadIdx.x + half_width] = c1;
        __syncthreads();
    }

    // Copy output back to global memory
    output[y * width + x] = s_output[threadIdx.y][threadIdx.x];
}
