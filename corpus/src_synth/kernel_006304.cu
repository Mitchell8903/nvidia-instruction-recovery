// task: Generate random initial states for a Monte Carlo simulation (int, uniformly distributed random numbers)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed for the random number generator
// bounds: grid and block sizes must be positive
// launch: None

extern "C" __global__ void kernel_entry(int* output, int num_elements, unsigned int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Initialize the state with a seed and an offset based on thread index
    unsigned int state = seed + idx;

    // Generate random numbers using a linear congruential generator (LCG)
    for (int i = 0; i < 5; ++i) { // Mixing steps to improve randomness
        state = state * 1664525UL + 1013904223UL;
    }

    // Scale the state to a range [0, num_elements)
    output[idx] = (int)(state % num_elements);
}
