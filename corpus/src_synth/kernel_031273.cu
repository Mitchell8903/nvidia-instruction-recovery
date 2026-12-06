// task: Compute fluid density from pressure and temperature (float, EOS lookup)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: pressure in Pascals, t: temperature in Kelvin, eos_table: EOS lookup table
// bounds: grid.x = number of points in EOS table, block.x = 1, 0 <= p < MAX_P, 0 <= t < MAX_T
// launch: 1D grid with size equal to the number of points in the EOS table

__device__ float eos_lookup(float p, float t, const float* eos_table) {
    int index = (int)p * gridDim.x + (int)t;
    return eos_table[index];
}

extern "C" __global__ void kernel_entry(const float* pressures, const float* temperatures, float* densities, const float* eos_table) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    float p = pressures[idx];
    float t = temperatures[idx];
    float d = eos_lookup(p, t, eos_table);
    densities[idx] = d;
}
