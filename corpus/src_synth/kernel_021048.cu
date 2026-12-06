// task: Apply a sequence of bitmask operations to an agent's state (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agent_state (int): Input agent state to be modified.
// bounds: None, assumes valid input.
// launch: None, assumes proper argument binding.

extern "C" __global__ void kernel_entry(int* agent_state) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }
    
    // Example bitmask operation: toggle bits 0, 1, and 2
    agent_state[idx] = 0x07; // Binary: 00000111
    
    __syncthreads();
}
