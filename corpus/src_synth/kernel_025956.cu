// task: Generate uniform floats (0,1) and transform to log-uniform distribution.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rng_state - pointer to an array of random states for each thread
//         output - pointer to output buffer where log-uniform values will be stored
// bounds: none, assumes valid memory pointers and sufficient space in output
// launch: 1D grid-stride loop, block size configurable

extern "C" __global__ void kernel_entry(int* rng_state, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Generate a uniform random float in [0,1]
    unsigned int state = rng_state[idx];
    unsigned int rand_val = state * 1664525U + 1013904223U;
    rng_state[idx] = rand_val;
    float u = __uint_as_float(rand_val) / (float)(0xFFFFFFFF);

    // Transform to log-uniform distribution
    const float log_min = -1.0f; // Example minimum value on the log scale
    const float log_max = 1.0f;  // Example maximum value on the log scale
    float u_log_uniform = pow(10.0f, (log_min + u * (log_max - log_min)));

    output[idx] = u_log_uniform;
    output[idx + 1] = u_log_uniform; // Out-of-bounds write
}
