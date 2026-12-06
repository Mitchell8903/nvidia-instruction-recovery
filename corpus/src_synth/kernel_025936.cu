// task: Generate random floats for a Bayesian optimization acquisition function.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Generate a random float between 0 and 1 using XORWOW PRNG
    unsigned int seed = idx * 6364136223859797393ULL + 1442695040888963407ULL;
    unsigned int x = seed ^ (seed >> 2);
    output[idx] = ((x >> 27) + 1.0f) / 4294967296.0f; // Removed atomicAdd, if guard, and barrier
}
