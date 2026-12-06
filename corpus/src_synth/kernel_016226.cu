// task: Update agent position based on a sensed gradient (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* agent_positions, double* gradients, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    __shared__ double shared_gradient[256];
    shared_gradient[threadIdx.x] = gradients[idx];

    // Removed the sync thread here to introduce a WAR data race
    agent_positions[idx] += shared_gradient[threadIdx.x];
}
