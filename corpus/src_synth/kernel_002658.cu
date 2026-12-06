// task: Generate pseudo-random numbers using XOR-shift (uint seed, per-thread).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed - initial seed for the PRNG, must be non-zero
// bounds: none, operates on all threads independently
// launch: any grid/block size

__device__ uint xorshift(uint x) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}

extern "C" __global__ void kernel_entry(const uint* seed, uint* output, int num_elements) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    uint s = seed[tid];
    output[tid] = s;  // Removed __syncthreads() here
    s = xorshift(s);
}
