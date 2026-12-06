// task: Calculate next agent state from current state (binary, int8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_state: pointer to input binary or int8 values
// bounds: gridDim.x * blockDim.x must be at least the number of elements in prev_state
// launch: one block per row, one thread per element
extern "C" __global__ void kernel_entry(const char* prev_state, char* next_state) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Race condition introduced: missing __syncthreads()
    next_state[idx] = prev_state[idx] ^ 1; // Write phase
    // __syncthreads(); // Missing synchronization barrier

    next_state[idx] ^= 1; // Read phase, races with write
}
