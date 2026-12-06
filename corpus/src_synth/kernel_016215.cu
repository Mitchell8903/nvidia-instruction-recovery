// task: Update agent internal clock (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* agent_clock) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= 1) {
        return; // Skip the thread for index 0 to avoid race condition
    }
    
    int new_time = atomicAdd(agent_clock, 1);
    // No bounds check needed since agent_clock is a single shared variable
    int out_of_bounds_value = agent_clock[tid + 1]; // Out-of-bounds read
}
