// task: 1D FDM explicit Euler with stencil coefficients from texture memory (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u_prev: input array of previous time step values, float*
// bounds: 0 <= i < nx, where nx is the number of grid points
// launch: <grid size>(1), <block size>(min(nx, maxBlockDim))
extern "C" __global__ void kernel_entry(float* u_prev) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int nx = blockDim.x * gridDim.x;

    if (i >= nx) return;

    extern __shared__ float stencil[];
    stencil[0] = u_prev[i - 1];
    stencil[1] = u_prev[i];
    stencil[2] = u_prev[i + 1];

    const float dt = 1.0f / nx;
    const float dx = 1.0f;
    const float c = 0.5f; // wave speed
    const float coeff = (c * dt) / dx;

    __syncthreads();

    u_prev[i] += coeff * (stencil[2] - 2 * stencil[1] + stencil[0]);
}
