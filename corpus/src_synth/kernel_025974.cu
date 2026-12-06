// task: Generate random doubles to initialize a neural network layer's weights.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n (number of elements), seed (initial seed for PRNG)
// bounds: n > 0, seed is an integer
// launch: grid-stride loop

__device__ double random_double(unsigned long long seed) {
    return ((seed * 1103515245 + 12345) & 0xFFFFFFFFFFFFF) / 9007199254740992.0;
}

extern "C" __global__ void kernel_entry(int n, unsigned long long* seed, double* weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        weights[idx] = random_double(seed[idx % blockDim.x]); // Race condition here
    }
}
