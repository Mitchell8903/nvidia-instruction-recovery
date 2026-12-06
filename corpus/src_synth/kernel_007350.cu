// task: Interpolate grid quantities to particle positions for PIC (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: array of particle positions and charges
// bounds: particles is a 2D array where each row contains [x, y, charge]
// launch: gridDim.x == blockDim.x, blockDim.y == 1

__device__ float interpolate(float* grid, int nx, int ny, float x, float y) {
    int xi = __float2int_rn(x);
    int yi = __float2int_rn(y);
    if (xi < 0 || xi >= nx-1 || yi < 0 || yi >= ny-1) return 0.0f; // Boundary check

    float dx = x - xi;
    float dy = y - yi;

    float q11 = grid[yi * nx + xi];
    float q12 = grid[(yi+1) * nx + xi];
    float q21 = grid[yi * nx + (xi+1)];
    float q22 = grid[(yi+1) * nx + (xi+1)];

    return (1-dx)*(1-dy)*q11 + dx*(1-dy)*q21 + (1-dx)*dy*q12 + dx*dy*q22;
}

extern "C" __global__ void kernel_entry(float* particles, float* grid, int nx, int ny, float* result) {
    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid >= blockDim.x * gridDim.x) return;

    float x = particles[pid * 3];
    float y = particles[pid * 3 + 1];
    float charge = particles[pid * 3 + 2];

    if (tid % 2 == 0) __syncthreads(); // Introduce barrier divergence

    result[pid] = interpolate(grid, nx, ny, x, y) * charge;
}
