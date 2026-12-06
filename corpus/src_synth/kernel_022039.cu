// task: Initialize bitstring population, one chromosome per warp, using __shfl_sync for distribution.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   population: pointer to the bitstring population, n: number of chromosomes, chromosome_len: length of each chromosome
// bounds: population is at least (n + 31) / 32 * 32 bytes, n is a multiple of warp size (32)
// launch: n must be a multiple of warp size

extern "C" __global__ void kernel_entry(char* population, int n, int chromosome_len) {
    const int tid = threadIdx.x;
    const int wid = threadIdx.y;
    const int bid = blockIdx.x;
    const long long global_index = (long long)bid * blockDim.y * blockDim.x + wid * blockDim.x + tid;

    if (global_index >= n) {
        return;
    }

    char* my_chromosome = population + global_index * chromosome_len;

    // Initialize the bitstring with a pattern using __shfl_sync
    for (int i = 0; i <= chromosome_len; ++i) { // Change '<' to '<='
        int bit = (tid + i) % 2; // Alternate bits for simplicity
        my_chromosome[i] = __shfl_sync(0xFFFFFFFF, bit, tid & 31);
    }
}
