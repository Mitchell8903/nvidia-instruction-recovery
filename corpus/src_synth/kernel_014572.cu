// task: Generate uniform float numbers (Mersenne Twister MT19937) into shared memory per block.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   out - output buffer for random numbers, seed - initial seed, num_threads - number of threads per block
// bounds: out must be at least num_threads in size, seed must be a valid 32-bit integer, num_threads must be positive and <= 1024
// launch: grid stride loop, block size must be <= 1024

__device__ unsigned int twist(unsigned int m) {
    return (m & 0x80000000) ? (m << 1) ^ 0x9908B0DF : (m << 1);
}

extern "C" __global__ void kernel_entry(float* out, unsigned int seed, int num_threads) {
    unsigned int tid = threadIdx.x;
    if (tid >= num_threads) return;

    unsigned int mt[624];
    mt[0] = seed;
    for (int i = 1; i < 624; ++i) {
        mt[i] = twist(mt[i - 1]) ^ (mt[i - 1] >> 30);
    }

    __shared__ float s_out[1024];
    int s_idx = tid % 1024;
    s_out[s_idx] = ((float)(mt[tid % 624]) * (1.0f / 4294967295.0f));
    if (tid < num_threads - 1) { __syncthreads(); } // Introduce barrier divergence

    if (tid < num_threads) {
        out[tid] = s_out[tid];
    }
}
