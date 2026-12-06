// task: FDM for Cahn-Hilliard equation (spatial update, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_u: output array, du: input array, dx2: spatial step squared, dt: time step, D: diffusivity
// bounds: 1 <= gridDim.x * blockDim.x <= size of d_u
// launch: (gridDim.x, blockDim.x) with sufficient shared memory
extern "C" __global__ void kernel_entry(double* d_u, const double* du, double dx2, double dt, double D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double s_du[32];
    int sh_idx = threadIdx.x;
    s_du[sh_idx] = du[idx];

    // Inject WAW data race by removing the conditional write
    s_du[31] = du[idx + gridDim.x * blockDim.x - 1];

    __syncthreads();

    double laplacian = (s_du[(sh_idx + 1) % 32] - 2 * s_du[sh_idx] + s_du[(sh_idx - 1 + 32) % 32]) / dx2;
    d_u[idx] = s_du[sh_idx] + dt * D * laplacian;
}
