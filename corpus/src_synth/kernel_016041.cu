// task: Compute surface momentum flux from wind speed (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u_wind, float* v_wind, float* zeta, float* sflux, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny - 1) return; // Bounds check for grid-stride loop

    float dzeta = zeta[idx + nx * (idy + 1)] - zeta[idx + nx * idy];
    sflux[idy * nx + idx] = u_wind[idx + nx * idy] * dzeta; // Removed if condition
}
