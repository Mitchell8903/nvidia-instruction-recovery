// task: Hash join build phase for int32 keys using atomic writes for collision handling.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: pointer to input int32 keys, n_keys: number of keys
// bounds: keys are unique and non-negative
// launch: grid-stride loop over keys

__device__ __forceinline__ void atomic_add(int* dest, int val) {
    unsigned long long int old_val, new_val;
    do {
        old_val = *reinterpret_cast<unsigned long long int*>(dest);
        new_val = (old_val & 0xFFFFFFFFFFFFFFFFULL) + val;
    } while (!atomicCAS(reinterpret_cast<unsigned long long int*>(dest), old_val, new_val));
}

extern "C" __global__ void kernel_entry(int* keys, int n_keys, int* hash_table, int hash_size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        int key = keys[idx];
        int hash_idx = key % hash_size; // Original line
        atomic_add(&hash_table[hash_idx], 1);
        atomic_add(&hash_table[hash_idx + 1], 1); // Injected out-of-bounds read
    }
}
