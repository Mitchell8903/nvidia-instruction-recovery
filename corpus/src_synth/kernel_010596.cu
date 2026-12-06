// task: FDM explicit scheme for a 1D grid, propagating two different option types simultaneously (e.g., call/put).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u - value grid, dt - time step, dx - space step, alpha - diffusion coefficient, type - option type (-1 for call, 1 for put)
// bounds: u is a 2D array with dimensions [grid_size][2] (0th column for call, 1st for put), dt > 0, dx > 0, alpha > 0
// launch: grid size and block size must be adjusted based on the problem scale

__device__ float fdm_step(float u, float dt, float dx, float alpha, int type) {
    return u + (alpha * dt / (dx * dx)) * (u - 2 * u + u);
}

extern "C" __global__ void kernel_entry(float* u, float dt, float dx, float alpha, int type) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Remove the synchronization barrier
        u[idx] = fdm_step(u[idx], dt, dx, alpha, type);
    }
}
