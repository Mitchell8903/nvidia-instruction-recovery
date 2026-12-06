// task: Update `double` cloud ice crystal growth rate from riming.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_crystal_growth_rate [output], d_riming_rate [input], d_cloud_water_content [input], d_environment_temperature [input], n_crystals [number of crystals]
// bounds: n_crystals > 0, all input arrays have at least n_crystals elements
// launch: each thread processes one crystal

__device__ double compute_growth_rate(double riming_rate, double cloud_water_content, double environment_temperature) {
    // Example growth rate formula (simplified)
    return riming_rate * cloud_water_content * (environment_temperature - 273.15);
}

extern "C" __global__ void kernel_entry(double* d_crystal_growth_rate, const double* d_riming_rate, const double* d_cloud_water_content, const double* d_environment_temperature, int n_crystals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_crystals) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    
    double growth_rate = compute_growth_rate(d_riming_rate[idx], d_cloud_water_content[idx], d_environment_temperature[idx]);
    
    d_crystal_growth_rate[idx] = growth_rate;
}
