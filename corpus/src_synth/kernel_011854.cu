// task: Global memory hash table (int key, int val) with fixed-size buckets and overflow chains
// injection_type: oob_read

#include <cuda_runtime.h>

#define BUCKET_SIZE 10
#define TABLE_SIZE 256

__device__ int hash(int key) {
    return key % TABLE_SIZE;
}

extern "C" __global__ void kernel_entry(int *keys, int *vals, int *results, int num_keys) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_keys) return;

    int key = keys[tid];
    int idx = hash(key);
    int bucket_start = idx * BUCKET_SIZE;
    int bucket_end = bucket_start + BUCKET_SIZE;

    bool found = false;
    for (int i = bucket_start; !found && i < bucket_end; ++i) {
        if (__ldcg(&keys[i]) == key) { // Remove bounds check
            results[tid] = __ldcg(&vals[i]); // Shift read index by +1
            found = true;
        }
    }

    if (!found) {
        results[tid] = -1; // Key not found
    }
}
