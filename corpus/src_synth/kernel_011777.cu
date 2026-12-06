// task: Cuckoo hashing (2-way) resize (int, int) table by rehashing to new global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table, int size, const int* keys, const int* values, int new_size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    const int key = keys[index];
    const int value = values[index];

    // Initialize shared memory
    __shared__ int shared_table[2][32]; // Assuming 2-way hashing and block size of 32

    for (int i = 0; i < 2; ++i) {
        shared_table[i][threadIdx.x] = -1;
    }
    __syncthreads();

    // Load data into shared memory
    int hash1 = key % new_size;
    int hash2 = (key / new_size + 1) % new_size;

    if (shared_table[0][hash1] == -1) {
        shared_table[0][hash1] = value; // WAW race introduced here
    } else if (shared_table[1][hash2] == -1) {
        shared_table[1][hash2] = value;
    } else {
        // Handle collision, e.g., by rehashing or another strategy
    }

    __syncthreads();

    // Write back to global memory
    table[index * 2] = hash1;
    table[index * 2 + 1] = shared_table[0][hash1];
}
