// task: Double hashing update (int key, int new_val) in shared memory table
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - integer key to hash, new_val - integer value to update in table
// bounds: key >= 0, new_val is arbitrary
// launch: grid-stride loop over keys

__device__ int hash_func(int key) {
    return (key * 23 + 17) % 256; // Simple hash function
}

extern "C" __global__ void kernel_entry(int* table, int n_keys, int* keys, int* new_vals) {
    int tid = threadIdx.x;
    __shared__ int shared_table[256];

    if (tid < 256) {
        shared_table[tid] = 0; // Initialize shared memory
    }
    __syncthreads();

    for (int key_index = blockIdx.x * blockDim.x + threadIdx.x; key_index < n_keys; key_index += blockDim.x * gridDim.x) {
        int key = keys[key_index];
        int hash1 = hash_func(key);
        int value = new_vals[key_index];

        if (tid == 0) { // Use atomicAdd to update shared memory safely
            atomicAdd(&shared_table[hash1], value);
        }
    }

    __syncthreads();

    if (tid < 256) {
        table[tid] = shared_table[tid + 1]; // Out-of-bounds read here
    }
}
