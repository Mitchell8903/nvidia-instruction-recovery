// task: Cuckoo hashing (k-way) insert (long long key, double val) specifying k hashes
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* keys, double* values, int* indices, long long key, double val, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int index = bid * blockDim.x + tid;

    if (index >= k) return; // Bounds check for shared memory access

    for (int i = 0; i <= k; ++i) { // Remove bounds check
        long long hash_key = key ^ i; // Example hash function
        if (keys[hash_key] == -1 || keys[hash_key] == key) {
            keys[hash_key] = key;
            values[hash_key] = val;
            indices[hash_key] = index + 1; // Shift write index by +1
            return;
        }
    }

    // If no slot found, handle collision (e.g., replace a random entry)
}
