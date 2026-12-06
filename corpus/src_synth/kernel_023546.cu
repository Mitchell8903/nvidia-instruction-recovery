// task: 2D FVM flux calculation using Godunov scheme (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u_left: left state variables (double)
//         u_right: right state variables (double)
// bounds: Assumes valid pointers to u_left and u_right arrays.
// launch: One thread per cell, grid and block sizes determined externally.

__device__ double godunov_flux(double* u_left, double* u_right) {
    // Example Godunov flux calculation
    double flux = 0.5 * (u_left[0] + u_right[0]) - 0.5 * fabs(u_right[1] - u_left[1]);
    return flux;
}

extern "C" __global__ void kernel_entry(double* u_left, double* u_right, double* fluxes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx < gridDim.x * blockDim.x) {
        fluxes[idx] = godunov_flux(&u_left[idx], &u_right[idx]);
    }
}
