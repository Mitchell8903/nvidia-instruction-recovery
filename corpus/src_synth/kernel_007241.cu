// task: Add momentum source term due to porous media (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, const float3* momentum_source, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Remove bounds guard
    if (true) {
        // Calculate global index
        long long idx = y * width + x;

        // Add momentum source term to output with out-of-bounds write
        output[idx] += momentum_source[idx].x;
        output[idx + 1] = 0.0f; // Out-of-bounds write
    }
}
