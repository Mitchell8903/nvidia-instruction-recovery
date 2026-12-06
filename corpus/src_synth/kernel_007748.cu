// task: Compute pressure correction for DFSPH (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pressure, float* density, float* volume, float* press_corr, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float density_i = density[idx];
    float volume_i = volume[idx];
    float pressure_i = pressure[idx];

    press_corr[idx] = (pressure_i - (density_i / volume_i)) * (1.0f / density_i);
}
