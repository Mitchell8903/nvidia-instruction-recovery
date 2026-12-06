// task: Count distinct pairs of (int32, float) using a global hash set.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input - input array of (int32, float) pairs
// bounds: len is the number of elements in d_input
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(int32_t* keys, float* values, int32_t* key_counts, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= len) return;  // Removed bounds guard
    int32_t key = keys[idx];
    float value = values[idx];

    // Simplified hash function for demonstration
    int hash_idx = (key % 1024) + (value * 1024);

    // Assuming shared memory is used to avoid global memory contention
    extern __shared__ int32_t shared_counts[];
    if (idx < len) {
        shared_counts[hash_idx] = 0;
    }
    __syncthreads();

    if (idx == hash_idx) {
        atomicAdd(&key_counts[hash_idx], 1);
    }

    __syncthreads();
}
