// task: Generate uniform float numbers (Xorshift32) for stochastic gradient descent noise.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32
// bounds: seed must be non-zero
// launch: grid-stride loop over elements, block size <= 1024

__device__ unsigned int xorshift32(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) {  // oob_read vulnerability
        unsigned int local_seed = seed ^ static_cast<unsigned int>(idx);
        output[idx] = xorshift32(local_seed);
    }
}
