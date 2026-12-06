// task: CT scatter estimation, float, single scatter approximation for projection data
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float value = input[y * width + x];
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent barrier
    }
    output[y * width + x] = value * 1.1f; // Example single scatter approximation
}
