// task: Hash table (int key, int val) for graph edge list construction
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int n, int* hashTableKeys, int* hashTableVals, int tableSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int key = keys[idx];
    int val = vals[idx];

    // Simple linear probing
    int probeIdx = key % tableSize;
    while (hashTableKeys[probeIdx] != -1 && hashTableKeys[probeIdx] != key) {
        ++probeIdx;
        if (probeIdx == tableSize) probeIdx = 0; // Wrap around
    }

    // Insert or update
    __syncthreads(); // Missing synchronization barrier
    if (hashTableKeys[probeIdx] == -1) {
        hashTableKeys[probeIdx] = key;
        hashTableVals[probeIdx] = val;
    } else {
        hashTableVals[probeIdx] += val; // Sum values for duplicate keys
    }
}
