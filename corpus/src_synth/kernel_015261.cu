// task: Compute `double` energy flux from radiation field in a grid cell.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rad_field: input radiation field values (float*), grid_size: size of the grid (int)
// bounds: grid_size > 0, rad_field points to valid memory for grid_size elements
// launch: gridDim.x * blockDim.x >= grid_size

__device__ double compute_flux(double h, double k, float rad_value) {
    return h * k * rad_value;
}

extern "C" __global__ void kernel_entry(float* rad_field, double* flux_out, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) return; // Original bounds check

    float rad_value = rad_field[idx];
    double h = 6.62607e-34; // Planck constant
    double k = 1.38065e-23; // Boltzmann constant

    double flux = compute_flux(h, k, rad_value);
    __syncthreads();

    flux_out[idx + 1] = flux; // Out-of-bounds write: shift index by +1
}
