// task: Perform Gauss-Seidel iteration step for a 2D elliptic solver (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* u - output array, float* v - input array, int w - width, int h - height, float dt - time step
// bounds: 0 <= x < w, 0 <= y < h
// launch: 1D grid of blocks, block size must be at least (2,2)
extern "C" __global__ void kernel_entry(float* u, float* v, int w, int h, float dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x <= w && y >= 1 && y <= h) { // Out-of-bounds read vulnerability
        u[y * w + x] = dt * (
            v[(y - 1) * w + x] +
            v[y * w + (x - 1)] +
            v[(y + 1) * w + x] +
            v[y * w + (x + 1)]
        ) / 4.0f;
    }
}
