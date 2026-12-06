// task: Linear probing insert (int key, int val) with pre-allocated slots for known keys
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TABLE_SIZE 1024
#define PROBE_LIMIT 8

__device__ void linearProbeInsert(int* table, int key, int val) {
    int index = key % TABLE_SIZE;
    for (int i = 0; i < PROBE_LIMIT; ++i) {
        if (threadIdx.x % 2 == 0 && table[index] == -1) { // Divergent barrier
            table[index] = key;
            table[index + TABLE_SIZE] = val;
            __syncthreads(); // Barrier inside the conditional branch
            return;
        }
        index = (index + 1) % TABLE_SIZE;
    }
}

extern "C" __global__ void kernel_entry(int* table, int* keys, int* vals, int numKeys) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numKeys) {
        linearProbeInsert(table, keys[idx], vals[idx]);
    }
}
