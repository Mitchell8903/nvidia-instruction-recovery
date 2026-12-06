// task: Generate uniform float numbers (PCG32) and fuse with a sigmoid activation (1/(1+exp(-rand))).
// injection_type: divergent_thread

// args:   seed: initial state for PCG32, out: output buffer
// bounds: gridDim.x * blockDim.x == size of out
// launch: 1D block and grid, no shared memory

#include <cuda_runtime.h>

static __device__ unsigned long long pcg32_random(unsigned long long* state) {
    const unsigned long long INC = 636413622380964352ULL;
    *state = (*state * INC) + 1442695040888963407ULL;
    return ((*state >> 18u) ^ (*state >> 59u));
}

static __device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(unsigned long long* seed, float* out, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    unsigned long long state = seed[idx];
    float random_number = pcg32_random(&state) / 4294967295.0f; // Normalize to [0, 1)
    out[idx] = sigmoid(random_number);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    seed[idx] = state;
}
