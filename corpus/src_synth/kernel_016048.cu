// task: Update sea ice velocity using stress divergence (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ u,
                                         float* __restrict__ v,
                                         const float* __restrict__ stress_divergence,
                                         int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= nx && y < ny) { // Removed the bounds guard for 'x'
        int idx = y * nx + x;
        u[idx] += stress_divergence[idx];
        v[idx] += stress_divergence[idx] * 0.5f; // Simplified for demonstration
    }
}
