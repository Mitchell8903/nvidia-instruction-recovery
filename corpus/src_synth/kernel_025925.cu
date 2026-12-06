// task: Generate random integers for a hash table probe sequence.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n: number of elements in the hash table (int), seed: initial seed value (int)
// bounds: n > 0, seed is arbitrary
// launch: grid-stride loop over n

__device__ int next_random(int state) {
    state = state * 1664525 + 1013904223;
    return state;
}

extern "C" __global__ void kernel_entry(int* keys, int* seeds, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n)
        return;

    int seed = seeds[idx];
    for (int i = 0; i < n; ++i) {
        int hash = next_random(seed);
        keys[i] = hash;
        seed = next_random(seed); // Removed the syncthreads() barrier
    }
}
