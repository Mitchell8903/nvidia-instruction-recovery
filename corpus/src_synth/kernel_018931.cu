// task: Compute Ix_squared (half, Ix*Ix)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float compute_ix_squared(float Ix) {
    return 0.5f * Ix * Ix;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = y * width + x;
        output[index] = compute_ix_squared(input[index]);
    }
}
