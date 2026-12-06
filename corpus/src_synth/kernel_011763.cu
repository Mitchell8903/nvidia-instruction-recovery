// task: Double hashing lookup (int key) with warp-level coordination
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - integer input key to look up
// bounds: key is non-negative and less than 2^31
// launch: any positive grid/block size, warp-coordinated

__device__ int hash_function(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int* output, int key_count, int table_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= key_count) return;

    int key = keys[idx];
    int hash1 = hash_function(key, table_size);
    int hash2 = 1 + (key % (table_size - 2));

    __shared__ int shared_values[32];

    shared_values[threadIdx.x] = values[hash1];
    __syncthreads();

    // Inject WAW data race here
    output[idx] = shared_values[0]; // Remove the if (threadIdx.x == 0) guard
}
