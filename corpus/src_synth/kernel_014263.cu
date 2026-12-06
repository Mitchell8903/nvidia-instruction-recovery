// task: 2D inverse Haar DWT for LL reconstruction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Example operation: simple averaging for demonstration
    __syncthreads();  // Removed to introduce race
    output[idx] = input[idx];
}
