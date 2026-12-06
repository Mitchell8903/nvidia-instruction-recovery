// task: Simulate lead time variability using uint PRNG (uint, random lead time generation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: uint, initial PRNG seed; num_samples: uint, number of samples to generate; output: uint*, output array for lead times
// bounds: seed >= 0, num_samples > 0, output array is at least num_samples elements
// launch: grid stride loop over num_samples, block size can vary

extern "C" __global__ void kernel_entry(uint seed, uint num_samples, uint* output) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Initialize PRNG state
    uint state = seed + idx;

    // Generate lead time using a simple LCG (Linear Congruential Generator)
    for (int i = 0; i < 10; ++i) { // Number of iterations to mix the seed
        state = state * 214013u + 2531011u;
    }
    uint lead_time = state % num_samples; // Ensure lead time is within bounds

    output[idx] = lead_time; // Race condition here, missing __syncthreads()
}
