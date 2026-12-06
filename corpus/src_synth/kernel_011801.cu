// task: Chained hash table lookup (int key) traversing global memory linked lists
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys:    Input array of integers to look up in the hash table
// bounds: keys is a pointer to an array of at least num_keys elements, num_keys > 0
// launch: grid-stride loop with block size <= 128

extern "C" __global__ void kernel_entry(int* keys, int* values, int* hash_table, int* output, int num_keys) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int g_size = blockDim.x * gridDim.x;

    for (int i = tid; i < num_keys; i += g_size) {
        const int key = keys[i];
        const int hash_index = key % 1024; // Simplified hash function

        bool found = false;
        int current = hash_table[hash_index];

        while (current != -1) {
            if (values[current] == key) {
                output[i] = values[current + 1];
                found = true;
                break;
            }
            current = hash_table[current];
        }

        if (!found) {
            output[i] = -1; // Key not found
        }

        if (tid < 64) { __syncthreads(); } // Introduce barrier divergence
    }
}
