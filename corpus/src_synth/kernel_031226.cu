// task: Update cell-centered pressure using flux terms (double, in-place, fused ops)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pressure: double*, the cell-centered pressure field
// bounds: pressure is a 2D array with dimensions [nx][ny]
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ __forceinline__ void updatePressure(double& p, const double& flux_x, const double& flux_y) {
    p -= (flux_x + flux_y);
}

extern "C" __global__ void kernel_entry(double* pressure, int nx, int ny) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    // Load fluxes from shared memory
    __shared__ double s_flux_x[256];
    __shared__ double s_flux_y[256];

    int local_idx = threadIdx.x;
    s_flux_x[local_idx] = 0.0; // Initialize to avoid undefined behavior
    s_flux_y[local_idx] = 0.0;

    if (ix > 0) {
        s_flux_x[local_idx] = pressure[(iy * nx) + (ix - 1)];
    }
    if (iy > 0) {
        s_flux_y[local_idx] = pressure[((iy - 1) * nx) + ix];
    }

    __syncthreads();

    // Apply flux updates
    updatePressure(pressure[(iy * nx) + ix], s_flux_x[local_idx], s_flux_y[local_idx]);

    __syncthreads();
}
