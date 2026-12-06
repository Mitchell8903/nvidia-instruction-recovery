// task: Accumulate global count of agents passing a threshold (atomic int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *agents - array of agent values to check
// bounds: agents is not null, gridDim.x * blockDim.x <= size of agents array
// launch: at least one block, all blocks contribute equally

extern "C" __global__ void kernel_entry(float* agents, int threshold, int* count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    if (agents[idx] > threshold) {
        atomicAdd(count, 1);
    }

    // Inject OOB read vulnerability
    agents[idx + 1]; // Read one element past the end of the array
}
