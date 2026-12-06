// task: Update agent behavior based on environmental humidity (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* agents, float* humidities) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= gridDim.x * blockDim.x) return;

    __syncthreads(); // Missing sync before read

    const float humidity = humidities[agent_idx];
    if (humidity < 0.3f) {
        // Move left
        agents[agent_idx] -= 1;
    } else if (humidity > 0.7f) {
        // Move right
        agents[agent_idx] += 1;
    }
}
