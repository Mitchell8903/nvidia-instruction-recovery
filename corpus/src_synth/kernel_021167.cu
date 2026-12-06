// task: Update a running minimum of encountered rewards (float, atomic_min)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rewards, float* min_reward) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Injected WAW data race vulnerability
    min_reward[0] = rewards[idx];
}
