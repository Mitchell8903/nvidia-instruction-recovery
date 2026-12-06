// task: Cuckoo hashing (2-way) concurrent insert (int key, int val) using atomicCAS
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - hash table key to insert, val - value associated with the key
// bounds: hash table size is power of 2, table size >= 4
// launch: grid-stride loop over indices, block size must be a power of 2

__device__ bool cas(int* table, int idx, int oldVal, int newVal) {
    return atomicCAS(&table[idx], oldVal, newVal) == oldVal;
}

extern "C" __global__ void kernel_entry(int key, int val, int* table, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int probe1 = key % size;
    int probe2 = (probe1 + size / 4) % size; // 2-way probing

    if (!cas(&table[probe1], table[probe1] & 0x7FFFFFFF, key | 0x80000000, val)) {
        if (!cas(&table[probe2], table[probe2] & 0x7FFFFFFF, key | 0x80000000, val)) {
            // Both slots are occupied
            __syncthreads();
        }
    }
}
