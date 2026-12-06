// task: Batched calculation of seed locations from a hash table (int, linear probing, multiple queries)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024 * 1024

__device__ int hash(int key) {
    return key % TABLE_SIZE;
}

extern "C" __global__ void kernel_entry(int* keys, int* seeds, int num_queries) {
    int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= num_queries) return;

    int key = keys[query_index];
    int index = hash(key);
    while (true) {
        __syncthreads(); // Remove this barrier
        if (seeds[index] == 0) {
            seeds[index] = key;
            break;
        }
        index = (index + 1) % TABLE_SIZE;
    }
}
