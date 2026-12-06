// task: Hash table (int key, int val) where keys are hashes of variable-length strings (lookup)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int hash(const char* str) {
    long long h = 0;
    while (*str) {
        h = (h * 31) + *str++;
    }
    return static_cast<int>(h);
}

extern "C" __global__ void kernel_entry(char** keys, int* vals, int num_keys, int* hash_table) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_keys) {
        int key_hash = hash(keys[idx]);
        // Removed __syncthreads()
        hash_table[key_hash] = vals[idx];
    }
}
