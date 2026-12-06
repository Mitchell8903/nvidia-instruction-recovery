// task: Calculate cell-centered pressure from equation of state (ideal gas, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_out: output array for cell-center pressures
//         u_in:  input array for internal energies
//         rho_in: input array for densities
//         gamma: adiabatic index
// bounds: u_in and rho_in are at least as large as the grid size (N)
// launch: N = grid_size * block_size, where block_size is a power of 2

__device__ float compute_pressure(float u, float rho, float gamma) {
    return (gamma - 1.0f) * rho * u;
}

extern "C" __global__ void kernel_entry(float* p_out, const float* u_in, const float* rho_in, float gamma) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    p_out[i] = compute_pressure(u_in[i], rho_in[i], gamma);
}
