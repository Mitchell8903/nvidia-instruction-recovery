// task: Cuckoo hashing (2-way) count elements with shared memory counters
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys: Pointer to array of input keys (const int*), nKeys: Number of keys (int), counts: Pointer to output counts (int*)
// bounds: keys and counts arrays are at least nKeys elements long
// launch: grid-stride loop over keys, shared memory counters for each bucket

__device__ int hash1(int key) {
    return key * 23 % 1024;
}

__device__ int hash2(int key) {
    return (key * 59 + 7) % 1024;
}

extern "C" __global__ void kernel_entry(const int* keys, int nKeys, int* counts) {
    extern __shared__ int sharedCounts[];

    const int tid = threadIdx.x;
    if (tid >= 1024) return;

    sharedCounts[tid] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nKeys; i += blockDim.x * gridDim.x) {
        int key = keys[i];
        int index1 = hash1(key);
        int index2 = hash2(key);

        if (atomicCAS(&counts[index1], 0, 0) == 0) {
            atomicAdd(&sharedCounts[tid], 1);
        } else if (atomicCAS(&counts[index2], 0, 0) == 0) {
            atomicAdd(&sharedCounts[tid], 1);
        }
    }

    __syncthreads();

    int total = 0;
    for (int i = 0; i < 1024; ++i) {
        if (i % blockDim.x == threadIdx.x) {
            total += sharedCounts[i];
        }
        __syncthreads();
        atomicAdd(&counts[0], total);
        __syncthreads();
    }
}
