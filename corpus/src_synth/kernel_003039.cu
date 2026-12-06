// task: Initialize pixel accumulation buffer to zero (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output_buffer, int width, int height) {
    // Calculate global index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    long long idx = static_cast<long long>(y) * width + x;

    // Remove bounds check
    // if (x >= width || y >= height) {
    //     return;
    // }

    // Initialize pixel accumulation buffer to zero
    output_buffer[idx] = 0.0f;
}
