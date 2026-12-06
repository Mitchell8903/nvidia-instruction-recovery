// task: Linear probing insert (int key, int val) with shared memory prime table size
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key - integer to insert, val - value associated with the key
// bounds: 0 <= key < table_size, table_size must be a power of 2 and fit in int
// launch: 1 block, variable threads per block

extern "C" __global__ void kernel_entry(int* table_keys, int* table_vals, int key, int val, int table_size) {
    const int tid = threadIdx.x;
    const int prime = 5; // Example prime number for probing
    bool found = false;

    // Shared memory to avoid bank conflicts
    __shared__ int s_table_keys[32];
    __shared__ int s_table_vals[32];

    if (tid < table_size) {
        s_table_keys[tid] = -1;
        s_table_vals[tid] = 0;
    }
    __syncthreads();

    // Linear probing loop
    for (int i = tid; !found && i < table_size; i += blockDim.x * gridDim.x) {
        int idx = (i + key) % table_size;

        if (s_table_keys[idx] == -1) {
            s_table_keys[idx] = key;
            s_table_vals[idx] = val;
            found = true;
        }
    }

    __syncthreads(); // Divergent barrier
    if (tid < 16) { __syncthreads(); } // Divergent thread divergence

    if (tid < table_size) {
        table_keys[tid] = s_table_keys[tid];
        table_vals[tid] = s_table_vals[tid];
    }
}
