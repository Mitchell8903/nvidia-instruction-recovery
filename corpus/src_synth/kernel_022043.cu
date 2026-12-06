// task: Initialize float population using a quasi-random sequence generator (e.g., Sobol).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *population - output array to store the generated population
// bounds: population must be allocated with enough space for the required elements
// launch: grid-stride loop, no shared memory, bounds-checked access

extern "C" __global__ void kernel_entry(float *population, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Sobol sequence parameters (simplified example)
        const float a = 17.0f; // Example coefficient
        const float b = 0.5f; // Example coefficient

        // Initialize the population with a quasi-random sequence using a simple linear transformation
        __shared__ float shared_val;
        if (threadIdx.x == 0) {
            shared_val = fmod(idx * a + b, 1.0f);
        }
        __syncthreads();
        population[idx] = shared_val; // Race condition here
    }
}
