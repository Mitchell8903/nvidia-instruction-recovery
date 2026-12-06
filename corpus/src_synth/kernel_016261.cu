// task: Schedule agent actions based on priority (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* priorities, int* actions, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_agents) {
        return;
    }
    
    float max_priority = -1.0f;
    int max_action = -1;
    
    for (int i = 0; i < num_agents; ++i) {
        if (priorities[i] > max_priority) {
            max_priority = priorities[i];
            max_action = actions[i]; // Remove __syncthreads()
        }
    }
    
    actions[idx] = max_action;
}
