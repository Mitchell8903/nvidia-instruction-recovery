// task: Chained hash table update (int key, int new_val) in shared memory for all nodes
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - search key to find node, new_val - value to store at found node
// bounds: gridDim.x * blockDim.x == number of unique keys to update
// launch: 1D block with 32 threads per block

__device__ int hash_function(int key) {
    return abs(key) % 1024; // Simplified hash function for demonstration purposes
}

extern "C" __global__ void kernel_entry(int* shared_memory, int key, int new_val) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int local_key = key;

    // Hash the key to find the starting position in shared memory
    int hash_index = hash_function(local_key);

    // Shared memory access is bounds-checked and safe for all positive grid/block sizes
    if (hash_index < 1024) {
        // Missing __syncthreads() here introduces a WAR race
        shared_memory[hash_index] = new_val;
    }
}
