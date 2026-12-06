// task: Cuckoo hashing (2-way) batched insert (int keys, int vals) with global atomics
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input array of keys to insert, vals: input array of values to insert, size: number of elements to insert, table: output table with two buckets per element
// bounds: keys and vals must have at least size elements each, table must have space for 2*size elements
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* keys, int* vals, int size, int* table) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= size) return;

    const int key = keys[idx];
    const int val = vals[idx];

    int bucket1 = key % 256;
    int bucket2 = (key / 256) % 256;

    while (true) {
        int* currentBucket;
        if (atomicCAS(table + bucket1, -1, key) == -1) {
            currentBucket = table + bucket1;
        } else if (atomicCAS(table + bucket2, -1, key) == -1) {
            currentBucket = table + bucket2;
        } else {
            __syncthreads(); // divergent_thread injection
            continue; // both buckets full, retry
        }

        int* entry = currentBucket + 8 * atomicAdd(currentBucket, 1);
        if (entry[0] == -1) { // empty slot found
            entry[0] = key;
            entry[1] = val;
            break;
        } else {
            __syncthreads();
        }
    }
}
