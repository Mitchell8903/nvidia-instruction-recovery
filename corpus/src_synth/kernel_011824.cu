// task: Chained hash table count unique keys (int key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys - input array of integer keys, N - number of keys
// bounds: 0 <= i < N for all accesses to keys[i]
// launch: grid-stride loop over keys

__device__ int hash(int key, int tableSize) {
    return key % tableSize;
}

extern "C" __global__ void kernel_entry(const int* keys, int N, int* counts, int tableSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += stride) {
        int key = keys[i];
        int bucket = hash(key, tableSize);
        atomicAdd(&counts[bucket + 1], 1); // OOB write vulnerability
    }
}
