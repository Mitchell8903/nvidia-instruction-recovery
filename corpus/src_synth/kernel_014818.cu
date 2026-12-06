// task: Generate uniform float numbers (WELL512a) for randomly sampling from a large dataset (indices).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for the WELL512a generator, n: number of random floats to generate, output: pointer to store the generated floats
// bounds: seed must be a positive integer, n must be a non-negative integer, output must point to valid memory with at least n elements
// launch: grid-stride loop over n with each thread generating one float

extern "C" __global__ void kernel_entry(unsigned int seed, int n, float* output) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // WELL512a generator constants
    const unsigned long long a = 0xABCD9876uLL;
    const unsigned long long b = 0x3C6EF1A2uLL;
    const unsigned long long c = 0x9BDEAF1CuLL;
    const unsigned long long d = 0x5F3D7BAEuLL;

    // Shared memory for state
    __shared__ unsigned long long s[18];
    if (tid < 18) {
        s[tid] = ((unsigned long long*)(&seed))[tid % 4];
    }
    __syncthreads();

    // WELL512a generator algorithm
    unsigned long long t, v;
    for (int i = tid; i < 18; i += blockDim.x * gridDim.x) {
        t = s[(i + 3) % 18];
        v = s[i] ^ (s[(i + 14) % 18] >> 27);
        s[i] = s[(i + 5) % 18] ^ (v << 26) ^ ((v >> 27) * a);
        s[(i + 3) % 18] = v ^ t;
    }
    if (tid < 9) { __syncthreads(); } // Divergent barrier

    // Generate random float
    unsigned long long r = s[tid];
    output[tid] = (r / static_cast<float>(0xFFFFFFFFFFFFFFFFuLL)) - 0.5f;
}
