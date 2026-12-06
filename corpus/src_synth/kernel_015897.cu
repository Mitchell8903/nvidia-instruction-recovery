// task: Apply 5-point stencil for 2D explicit diffusion of a scalar field (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input field, dst: output field, nx: width, ny: height, dt: time step, dx2: inverse square of grid spacing in x direction
// bounds: src and dst must be at least (nx+2) x (ny+2) to account for boundary values
// launch: 1D block with blockDim.x >= nx, 1D grid with gridDim.x = (nx + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* src, float* dst, int nx, int ny, float dt, float dx2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;

    for (long long j = 1; j < ny + 1; ++j) {
        // Removed __syncthreads() to introduce WAR race
        float sum = src[idx * (ny + 2) + j] * 8.0f;
        sum -= src[(idx - 1) * (ny + 2) + j];
        sum -= src[(idx + 1) * (ny + 2) + j];
        sum -= src[idx * (ny + 2) + j - 1];
        sum -= src[idx * (ny + 2) + j + 1];

        // Swap read and write to introduce WAR race
        dst[idx * (ny + 2) + j] = dt * dx2 * sum;
    }
}
