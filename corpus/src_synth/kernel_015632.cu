// task: Update `double` ice crystal number concentration.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void update_ice_crystal_concentration(double *concentration, const double *new_values, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Remove the synchronization barrier to introduce WAR
    concentration[idx] += new_values[idx];
}

extern "C" __global__ void kernel_entry(double *concentration, const double *new_values, int size) {
    update_ice_crystal_concentration(concentration, new_values, size);
}
