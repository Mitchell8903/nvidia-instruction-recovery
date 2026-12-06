// task: Apply open boundary conditions using a radiation scheme (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* u: input/output array of values at grid points
// bounds: 1 <= width, height <= 512
// launch: blockIdx.x, blockIdx.y * blockDim.x + threadIdx.x < width * height

__device__ void radiation_scheme(float& value) {
    // Example radiation scheme: apply a simple exponential decay
    value *= 0.9f;
}

extern "C" __global__ void kernel_entry(float* u, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Apply radiation scheme to boundary points
    if (idx < width || idx >= width * (height - 1)) { // top and bottom boundaries
        radiation_scheme(u[idx]);
    }
}
