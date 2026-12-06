// task: Estimate 1D integral with LCG RNG, per-thread RNG state stored in shared memory, and atomic float sum, for fixed seed per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array of floats, n: size of the array, seed: initial seed for LCG, num_samples: number of samples per thread
// bounds: x is a valid pointer to an array of at least n elements, 0 <= seed < 2^32, 0 <= num_samples
// launch: grid-stride loop, one block, multiple threads

__device__ float lcg(float* state) {
    *state = (*state * 1664525.0 + 1013904223.0) / (1 << 32);
    return *state;
}

extern "C" __global__ void kernel_entry(float* x, float* result, int n, unsigned int seed, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_state[256];
    int tid = threadIdx.x;
    if (tid < 256) {
        shared_state[tid] = seed + static_cast<float>(tid);
    }
    // Removed __syncthreads() here to introduce a RAW race
    // __syncthreads();

    float local_sum = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        float u1 = lcg(&shared_state[tid]);
        float u2 = lcg(&shared_state[tid]);
        int idx_sample = static_cast<int>(u1 * n);
        if (idx_sample >= n) continue;
        local_sum += x[idx_sample] * (1.0f - u2);
    }
    // Removed __syncthreads() here to introduce a RAW race
    // __syncthreads();

    atomicAdd(result + blockIdx.x, local_sum / num_samples);
}
