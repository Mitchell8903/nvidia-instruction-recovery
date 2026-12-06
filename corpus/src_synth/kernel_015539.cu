// task: Compute `double` ocean surface momentum flux (wind stress).
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: wind velocity in x-direction [m/s]
// bounds: u is 2D array of size (nx, ny)
// launch: grid dim = (1, 1), block dim = (nx, ny)

__device__ double compute_momentum_flux(double u) {
    return u * u; // Simplified model for momentum flux
}

extern "C" __global__ void kernel_entry(const double* u, double* momentum_flux, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny) {
        momentum_flux[idx] = compute_momentum_flux(u[idx]);
    }
}
