// task: Count agents crossing a specific virtual line (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool is_crossing(float pos, float line_pos) {
    return pos > line_pos;
}

extern "C" __global__ void kernel_entry(float* pos, int n_agents, float line_pos, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_agents) {
        return;
    }
    
    bool crossing = is_crossing(pos[idx], line_pos);
    
    // Removed __syncthreads() here
    if (crossing) {
        atomicAdd(result, 1);
    }
}
