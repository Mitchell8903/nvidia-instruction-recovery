// task: Apply clamping boundary conditions (half) to particle positions in-place.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: pointer to float array of particle positions
// bounds: x contains valid float values at all indices
// launch: 1D grid, 1D block, each thread processes one element

__device__ void clamp_half(float* x, float half) {
    if (*x < -half) *x = -half;
    else if (*x > half) *x = half;
}

extern "C" __global__ void kernel_entry(float* x, int n, float half) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    clamp_half(&x[idx], half); // Original line
    clamp_half(&x[idx + 1], half); // Injected oob_write vulnerability
}
