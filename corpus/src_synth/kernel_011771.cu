// task: Cuckoo hashing (2-way) lookup (int key) from global memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key: int - The key to look up.
// bounds: None - Assumes valid keys and that the hash table is properly initialized.
// launch: Can handle any grid/block size.

extern "C" __global__ void kernel_entry(int* table, const int key) {
    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to avoid accessing out-of-bounds memory
    if (idx >= gridDim.x * blockDim.x) return;

    // Cuckoo hash function: use two indices based on the key
    int hash1 = key % 256;
    int hash2 = (key / 256) % 256;

    // Remove __syncthreads() to introduce race condition
    table[hash1] = key;  // Write phase

    if (table[hash1] == key || table[hash2] == key) {
        // Found the key, perform any necessary actions (e.g., mark success)
        return;
    }

    // Not found, perform any necessary actions (e.g., mark failure)
}
