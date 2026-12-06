// task: Generate `int` random numbers for choosing event branch in a state machine (modulo arithmetic, per-thread)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial random seed for each thread
// bounds: seed > 0
// launch: threads >= 1

__device__ int next_random(int *state) {
    // Simple linear congruential generator
    *state = (*state * 1664525 + 1013904223) & 0xFFFFFFFF;
    return *state >> 24; // Return a random number in [0, 255]
}

extern "C" __global__ void kernel_entry(int *output, int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_state = seed + idx; // Initialize local state with unique seed

    output[0] = next_random(&local_state) % 256; // Generate a random number in [0, 255]
}
