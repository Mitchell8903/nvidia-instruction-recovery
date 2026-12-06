// task: Generic pseudo-random number generation for nonce (XOR-shift based)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed value, state: shared state array for parallel threads
// bounds: 0 <= state[i] < UINT_MAX for all i in [0, blockDim.x)
// launch: block size must be at least 1

extern "C" __global__ void kernel_entry(unsigned int* state) {
    unsigned long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned int s_state[32];

    // Initialize shared memory
    if (threadIdx.x < 32) {
        s_state[threadIdx.x] = state[tid];
    }
    __syncthreads();

    // XOR-shift random number generator
    for (int i = 0; i < 10; ++i) {
        unsigned int x = s_state[(threadIdx.x + 1) % 32]; // Removed bounds guard
        unsigned int y = s_state[(threadIdx.x + 14) % 32];
        unsigned int z = s_state[(threadIdx.x + 28) % 32];

        s_state[threadIdx.x] = x ^ (x << 27);
        s_state[threadIdx.x] ^= s_state[(threadIdx.x + 9) % 32];
        s_state[threadIdx.x] ^= y ^ (y << 17);
        s_state[threadIdx.x] ^= z ^ (z << 31);

        // Store the result
        state[tid] = s_state[threadIdx.x];
    }

    __syncthreads();
}
