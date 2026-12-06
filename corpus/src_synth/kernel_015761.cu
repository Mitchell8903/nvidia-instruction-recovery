// task: Update `double` cloud droplet sedimentation rate.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rho_d: double pointer to droplet densities, rho_a: double pointer to air densities, g: gravity constant
// bounds: rho_d and rho_a are at least grid_size elements long
// launch: gridDim.x * blockDim.x >= grid_size

__device__ double sedimentation_rate(double rho_d, double rho_a, double g) {
    return (rho_d - rho_a) * g;
}

extern "C" __global__ void kernel_entry(double* rho_d, double* rho_a, double g, double* rates, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(grid_size)) {
        rates[idx] = sedimentation_rate(rho_d[idx], rho_a[idx], g);
    }
}
