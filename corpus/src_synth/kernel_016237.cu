// task: Update agent age (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ages, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_agents)) return;

    // Introduce WAW data race by removing the atomicAdd
    ages[idx] = ages[idx] + 1.0f;  // Plain non-atomic write instead of atomicAdd
}
