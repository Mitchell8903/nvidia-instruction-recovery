// task: Update vehicle states by reading previous state from texture memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   prev_state: input texture memory with previous state floats, 
//         cur_state: output device array to store updated state floats,
//         num_elements: number of elements in the arrays
// bounds: prev_state and cur_state must be allocated and accessible by all threads.
// launch: block size should be multiples of 32 for optimal performance

extern "C" __global__ void kernel_entry(const float *prev_state, float *cur_state, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) { // Change to <= to introduce oob_read
        // Example update: add a constant value to the previous state
        cur_state[idx] = prev_state[idx] + 1.0f; // Replace with actual update logic

        __syncthreads();
    }
}
