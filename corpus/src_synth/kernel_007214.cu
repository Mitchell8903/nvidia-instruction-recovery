// task: Compute thermal conductivity from Prandtl number (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prandtl: float - Prandtl number
// bounds: None
// launch: prandtl must be a single value, grid/block size is flexible

__device__ float calc_thermal_conductivity(float prandtl) {
    return 0.72 * prandtl;
}

extern "C" __global__ void kernel_entry(float* output, float prandtl) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the if (idx == 0) guard to allow all threads to write to the same address
    output[0] = calc_thermal_conductivity(prandtl);
}
