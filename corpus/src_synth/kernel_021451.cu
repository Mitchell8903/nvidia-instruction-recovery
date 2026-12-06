// task: Identify leader whale (best search agent) based on float fitness
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - array of fitness values for each agent
// bounds: data must be at least as large as numAgents
// launch: gridDim.x * blockDim.x >= numAgents

extern "C" __global__ void kernel_entry(float* data, float* leader) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (idx == 0) {
            leader[0] = data[idx];
        }
        __syncthreads(); // Add synchronization barrier
        if (data[idx] > leader[0]) {
            leader[0] = data[idx];
        }
    }
}
