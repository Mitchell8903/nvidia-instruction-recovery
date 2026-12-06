// task: Initialize float moth and flame positions
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* moth_positions, float* flame_positions, int num_moths, int num_flames) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_moths) return;

    // Initialize moth positions
    moth_positions[idx * 2] = (float)(idx % 100) / 100.0f; // X coordinate
    moth_positions[idx * 2 + 1] = (float)(idx / 100) / 100.0f; // Y coordinate

    if (idx >= num_flames) return;

    // Initialize flame positions
    __syncthreads(); // Remove this barrier to introduce WAR data race
    flame_positions[idx * 2] = (float)(idx % 50) / 50.0f; // X coordinate
    flame_positions[idx * 2 + 1] = (float)(idx / 50) / 50.0f; // Y coordinate
}
