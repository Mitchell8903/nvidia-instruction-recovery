// task: Generate key-dependent `float` pseudo-random sequence for spread spectrum embedding using constant memory seed and warp-level XOR.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key: 32-bit seed for the PRNG, n: number of floats to generate, output: pointer to output array
// bounds: key >= 0, n > 0, output is allocated and accessible by the kernel
// launch: (n + 255) / 256 blocks, 256 threads per block

const unsigned int PRNG_MULTIPLIER = 1664525;
const unsigned int PRNG_ADDEND = 1013904223;

extern "C" __global__ void kernel_entry(unsigned int key, int n, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;
    long long linear_index = static_cast<long long>(tid + bid * total_threads);

    // Initialize shared memory for XOR operations
    __shared__ unsigned int xor_shmem[32];
    xor_shmem[tid] = key;

    float rand_val;
    for (int i = linear_index; i < n; i += total_threads) {
        // Generate pseudo-random number using a simple LCG
        unsigned int seed = xor_shmem[tid];
        seed = PRNG_MULTIPLIER * seed + PRNG_ADDEND;
        xor_shmem[tid] = seed;

        // Convert seed to float
        rand_val = static_cast<float>(seed);

        // Apply warp-level XOR for spread spectrum embedding
        for (int j = 16; j > 0; j >>= 1) {
            __syncthreads();
            if (tid < j) {
                xor_shmem[tid] ^= xor_shmem[tid + j];
            }
        }

        output[i] = rand_val * (xor_shmem[0] & 0x7F800000); // Normalize to [0, 1)

        __syncthreads();
    }

    __syncthreads();
}
