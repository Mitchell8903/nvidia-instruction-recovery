// task: Batched hash table (int key, int val) lookup with gather operation for results
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys - input array of keys to look up
//         vals - input array of values corresponding to keys
//         key  - single key to find in the table
// bounds: keys and vals must be same length, at least one element each
// launch: minimum grid stride is required for correctness

__device__ int hash(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int key, int* result) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= gridDim.x * blockDim.x) return;

    int index = hash(key, keys[global_idx]);
    while (keys[index] != key && keys[index] != -1) {
        index = (index + 1) % keys[0];
    }

    __syncthreads(); // Remove this line

    if (keys[index] == key) {
        result[global_idx] = vals[index];
    } else {
        result[global_idx] = -1;
    }
}
