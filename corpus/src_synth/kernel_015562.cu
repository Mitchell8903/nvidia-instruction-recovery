// task: Compute `float` atmospheric vorticity (vertical component) on a staggered grid.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: float* - U-component of velocity on staggered grid
// bounds: u is assumed to be of size (nx+1)*(ny+1)
// launch: 1D block, 1D grid with at least nx blocks

extern "C" __global__ void kernel_entry(float* u) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nx = blockDim.x * gridDim.x - 1;
    if (idx >= nx) return;

    __shared__ float s_u[2];

    // Load data into shared memory
    s_u[0] = u[idx];
    s_u[1] = u[idx + 1];

    // Compute vorticity at the midpoint between grid points idx and idx+1
    const float vorticity = (s_u[1] - s_u[0]) / 2.0f;

    // Store result back to global memory
    u[idx + nx * ((idx / (nx + 1)) + 1)] = vorticity; // Removed __syncthreads()
}
