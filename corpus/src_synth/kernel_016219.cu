// task: Resolve agent-environment collisions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos[3] - agent position as float3
// bounds: pos[i] is in [0, 1) for i = 0, 1, 2
// launch: gridDim.x * blockDim.x agents
extern "C" __global__ void kernel_entry(float* pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Ensure bounds are respected
    float px = pos[idx];
    if (px < 0.0f || px >= 1.0f) return;

    __syncthreads(); // Missing barrier

    // Simulate collision resolution: reflect agent back within bounds
    if (px < 0.5f) {
        pos[idx] = -px;
    } else {
        pos[idx] = 2.0f - px;
    }
}
