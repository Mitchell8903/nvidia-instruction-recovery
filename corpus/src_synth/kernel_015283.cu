// task: Compute `double` heating rate from X-ray radiation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_ray_flux: double pointer to X-ray flux data
// bounds: gridDim.x * blockDim.x >= number of elements in x_ray_flux
// launch: one block per element

__device__ double calculate_heating_rate(double x_ray_flux) {
    // Placeholder for heating rate calculation logic
    return x_ray_flux * 0.1; // Example calculation
}

extern "C" __global__ void kernel_entry(double* x_ray_flux, double* heating_rates) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        double flux = x_ray_flux[idx];
        double rate = calculate_heating_rate(flux);
        // Removed __syncthreads()
        heating_rates[idx] = rate; // Race condition here
    }
}
