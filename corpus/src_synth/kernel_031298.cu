// task: Update rock thermal expansion coefficient (double, temperature dependent)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_coeffs: output array for thermal expansion coefficients (double*)
//         d_temps: input array for temperatures (double*)
//         n_elements: number of elements to process
// bounds: n_elements > 0, all elements in d_temps are within valid temperature range
// launch: grid stride loop with shared memory for efficiency

__device__ double compute_thermal_expansion(double temp) {
    // Example formula for thermal expansion coefficient: a = alpha * (T - T_ref)
    const double alpha = 3.0e-5; // example coefficient
    const double T_ref = 273.15; // reference temperature in Kelvin
    return alpha * (temp - T_ref);
}

extern "C" __global__ void kernel_entry(double* d_coeffs, const double* d_temps, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    double coeff = compute_thermal_expansion(d_temps[idx]);
    d_coeffs[idx] = coeff; // Removed atomicAdd

    __syncthreads();
}
