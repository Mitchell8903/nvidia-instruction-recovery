// task: Compute Spalart-Allmaras production term (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field (float), du_x: derivative of velocity w.r.t. x (float), du_y: derivative of velocity w.r.t. y (float), nut: turbulent viscosity (float)
// bounds: 2D grid, no boundary conditions applied
// launch: 1D grid, block size must be power of two

__device__ float sas_production(float u, float du_x, float du_y, float nut) {
    return nut * ((du_x * u) + (du_y * u));
}

extern "C" __global__ void kernel_entry(const float* u, const float* du_x, const float* du_y, const float* nut, float* production, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny) {
        long long x = idx % nx;
        long long y = idx / nx;

        float u_value = u[idx];
        float du_x_value = du_x[idx];
        float du_y_value = du_y[idx];
        float nut_value = nut[idx];

        // Missing __syncthreads() here
        production[idx] = sas_production(u_value, du_x_value, du_y_value, nut_value);
    }
}
