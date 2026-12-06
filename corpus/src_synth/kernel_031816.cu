// task: Propagate vehicle states across a 1D road segment (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* states - pointer to input and output array of vehicle states
// bounds: int size - number of elements in the states array, must be >= 1
// launch: grid-stride loop, single block, size threads

extern "C" __global__ void kernel_entry(float* states, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Modified line: out-of-bounds write vulnerability
        float new_state = states[idx];
        // Example operation: propagate state forward by 0.1
        new_state += 0.1f;
        
        states[idx] = new_state;
    }
}
