// task: 2D Trapezoidal Rule for float 2D Gaussian (exp(-(x^2+y^2))) on a grid with cooperative groups reduction with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    __shared__ float shared[16][16];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float val = exp(-(input[y * width + x] * input[y * width + x]));
    shared[threadIdx.y][threadIdx.x] = val;

    // Remove the synchronization barrier
    // __syncthreads();

    // Reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.y][threadIdx.x] += shared[threadIdx.y][threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result for each row to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&output[blockIdx.y * blockDim.x / 2], shared[threadIdx.y][0]);
    }

    __syncthreads();

    // Reduction across rows using L1 cache hint
    if (y % 32 == 0 && threadIdx.x < 8) {
        for (int i = 1; i <= 4; ++i) {
            atomicAdd(&output[blockIdx.y * blockDim.x / 2 + i], shared[threadIdx.y][threadIdx.x]);
        }
    }

    __syncthreads();

    // Final reduction across the block
    if (x == 0 && y == 0) {
        float sum = 0;
        for (int i = 0; i < blockDim.y / 32; ++i) {
            atomicAdd(&sum, output[i * width]);
        }
        atomicAdd(output, sum);
    }
}
