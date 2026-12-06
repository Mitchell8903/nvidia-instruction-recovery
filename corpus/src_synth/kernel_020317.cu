// task: Generate a random initial configuration for an amorphous material (float, packing algorithm)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Generate random initial configuration
    positions[idx] = __sinf(idx * 12345.67f) * 0.5f; // Simple pseudo-random value
}
