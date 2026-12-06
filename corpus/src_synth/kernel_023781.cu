// task: FDM for 1D Reaction-Diffusion system (implicit Euler, tridiagonal solve, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u0: input grid at time t-1, u1: output grid at time t, dx2: 1/(dx*dx), dt: time step
// bounds: u0 and u1 are of size nx, dx2 > 0, dt > 0
// launch: gridDim.x = (nx + blockDim.x - 1) / blockDim.x, blockDim.x <= nx

extern "C" __global__ void kernel_entry(float* u0, float* u1, float dx2, float dt, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;

    __shared__ float s_u[3];

    if (threadIdx.x == 0) {
        s_u[0] = u0[idx - 1];
    } else if (threadIdx.x == 1) {
        s_u[1] = u0[idx];
    } else if (threadIdx.x == 2) {
        s_u[2] = u0[idx + 1];
    }

    // Removed __syncthreads()

    if (idx == 0) {
        u1[idx] = u0[idx] - dt * (s_u[2] - 2 * s_u[1]);
    } else if (idx == nx - 1) {
        u1[idx] = u0[idx] - dt * (2 * s_u[1] - s_u[0]);
    } else {
        u1[idx] = u0[idx] - dt * (s_u[2] - s_u[0]) / dx2;
    }
}
