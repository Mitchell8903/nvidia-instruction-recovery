// task: Calculate `double` atmospheric moist static energy profile.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T - double* input temperature array in Kelvin
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ double moist_static_energy(double T) {
    const double cp = 1005.7; // specific heat capacity of air at constant pressure in J/kg/K
    const double g = 9.81;   // gravitational acceleration in m/s^2
    const double Lv = 2.5e6; // latent heat of vaporization of water in J/kg

    return cp * T + Lv / (T - 373.16) * (exp((T - 300) / 4089) - 1);
}

extern "C" __global__ void kernel_entry(double* T, double* E, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    if (threadIdx.x < 128) {
        __syncthreads();
    }

    E[k * ny * nx + j * nx + i] = moist_static_energy(T[k * ny * nx + j * nx + i]);
}
