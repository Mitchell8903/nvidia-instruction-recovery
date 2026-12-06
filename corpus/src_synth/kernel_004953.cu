// task: Linear probing hash table search for `int` key
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

extern "C" __global__ void kernel_entry(int* keys, int* values, int* query_keys, int* results, int num_queries) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_queries) return;

    int query_key = query_keys[tid];
    int index = query_key % TABLE_SIZE;

    for (int i = 0; i < TABLE_SIZE; ++i) {
        int idx = (index + i) % TABLE_SIZE;
        if (keys[idx] == query_key) {
            results[tid] = values[idx];
            return;
        }
        if (keys[idx] == -1) break; // Empty slot
    }

    __syncthreads(); // Divergent barrier

    results[tid] = -1; // Key not found
}
