// task: Implement LBM bounce-back boundary condition on wall (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* lattice, float* boundaryValues, int nx, int ny) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < nx && y >= 0 && y <= ny) { // Introduce out-of-bounds read by changing "< ny" to "<= ny"
        // Boundary condition at the wall
        if (y == 0) { // Top boundary
            lattice[(ny - 1) * nx + x] = boundaryValues[x];
        }
    }
}
