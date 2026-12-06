// task: Compute `float` sea ice internal stress divergence.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ ice_stress,
    float* __restrict__ stress_divergence,
    int nx, int ny) {
    
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    const long long idx_center = j * nx + i;
    const long long idx_north  = ((j - 1) + ny) % ny * nx + i;
    const long long idx_south  = ((j + 1) % ny) * nx + i;
    const long long idx_east   = j * nx + ((i + 1) % nx);
    const long long idx_west   = j * nx + ((i - 1) + nx) % nx;

    float dsdx_center = (ice_stress[idx_east] - ice_stress[idx_west]) / 2.0f;
    stress_divergence[idx_center] = dsdx_center; // Removed __syncthreads() and swapped read and write
    float dsdy_center = (ice_stress[idx_north] - ice_stress[idx_south]) / 2.0f;

    stress_divergence[idx_center] += dsdy_center;
}
