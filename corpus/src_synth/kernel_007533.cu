// task: Calculate internal energy changes due to pressure work (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   press: pressure at each point in space (float*)
//         volume_change: change in volume at each point (float*)
//         num_points: total number of points (int)
// bounds: num_points > 0
// launch: gridDim.x * blockDim.x >= num_points

__device__ float calculate_internal_energy(float press, float volume_change) {
    return press * volume_change;
}

extern "C" __global__ void kernel_entry(const float* press, const float* volume_change, float* internal_energy, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) return;

    float energy = calculate_internal_energy(press[idx], volume_change[idx]);
    // Removed __syncthreads() here
    internal_energy[idx] = energy;
}
