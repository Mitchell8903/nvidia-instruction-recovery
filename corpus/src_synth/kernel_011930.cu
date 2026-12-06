// task: Hash table (int key, int val) for performing histogram calculation on input data
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_keys: input keys array, d_vals: input values array, n: number of elements
// bounds: d_keys and d_vals must be at least n elements long
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(int* d_keys, int* d_vals, int* d_hash_table, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        const int key = d_keys[tid];
        atomicAdd(&d_hash_table[key], d_vals[tid]);
    }
}
