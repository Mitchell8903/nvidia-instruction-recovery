// task: Update `double` atmospheric specific heat capacity of moist air.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_cspc [out] - updated specific heat capacity of moist air
// bounds: N >= 1, 0 <= i < N
// launch: grid-stride loop with linear index calculation

__device__ double compute_specific_heat_capacity(double temperature) {
    // Example formula for specific heat capacity of moist air
    return 2.5 + 0.006 * temperature;
}

extern "C" __global__ void kernel_entry(double* d_cspc, const double* d_temperatures, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N - 1) return; // Change to idx >= N to introduce out-of-bounds read

    double temp = d_temperatures[idx];
    d_cspc[idx] = compute_specific_heat_capacity(temp);
}
