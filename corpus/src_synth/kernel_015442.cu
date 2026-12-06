// task: Calculate `double` stellar core mass fraction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double safe_div(double num, double den) {
    return (den == 0.0) ? 0.0 : num / den;
}

extern "C" __global__ void kernel_entry(double* stellar_mass, double* core_mass_fraction, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n) {
        // Introducing WAW data race by removing the atomic operation
        core_mass_fraction[index] = stellar_mass[index];
    }
}
