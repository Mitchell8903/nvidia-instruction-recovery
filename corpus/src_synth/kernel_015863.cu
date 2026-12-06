// task: Diagnose `float` atmospheric vertical velocity.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float velocity = input[y * width + x + 1]; // Out-of-bounds read
    output[y * width + x] = velocity; // Example operation, replace with actual logic
}
