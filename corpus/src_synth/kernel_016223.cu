// task: Accumulate global count of agents in a specific state (atomic int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state_id: int - The target agent state to count.
// bounds: None
// launch: grid-stride loop, any positive grid/block size

__device__ void atomic_add(int* counter, int value) {
    atomicAdd(counter, value);
}

extern "C" __global__ void kernel_entry(int* states, int* counter, int num_agents) {
    long long agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_id <= static_cast<long long>(num_agents)) { // oob write vulnerability
        if (__ldg(&states[static_cast<int>(agent_id)]) == __ldg(counter)) {
            atomic_add(counter, 1);
        }
    }
}
