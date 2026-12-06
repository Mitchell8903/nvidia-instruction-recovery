// task: Simulate `int` traffic light state change, scheduling next change event (shared memory array)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* states - shared memory array to store current and next states of traffic lights
// bounds: states is at least 3 elements long, each element can be 0 (red), 1 (yellow), or 2 (green)
// launch: grid size must be 1, block size must be at least 3
extern "C" __global__ void kernel_entry(int* states) {
    int tid = threadIdx.x;
    if (tid < 2) {  // Modified condition to introduce barrier divergence
        // Simulate state change logic
        states[tid] += 1;  // Cycle through states: red -> yellow -> green -> red
        if (states[tid] > 2) {
            states[tid] = 0;
        }
        __syncthreads();  // Ensure all threads are done before continuing
    }
}
