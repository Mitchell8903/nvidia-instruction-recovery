// task: CEM calculate resonance frequency (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input data array of floats
// bounds: grid size must be at least 1, block size must be at least 1 and evenly divide number of elements in x
// launch: kernel will calculate the resonance frequency for each element in x

__device__ float calculate_resonance_frequency(float x) {
    // Example implementation: simple harmonic motion frequency calculation
    return 2 * M_PI / sqrt(x);
}

extern "C" __global__ void kernel_entry(const float* __restrict__ x, float* __restrict__ output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int global_id = bid * blockDim.x + tid;

    if (global_id < n) {
        float freq = calculate_resonance_frequency(x[global_id]);
        output[global_id] = freq; // Remove __syncthreads() before this line
    }
}
