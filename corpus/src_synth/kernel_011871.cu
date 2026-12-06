// task: Hash table (int key, int val) with probabilistic deletion for approximate data structures
// injection_type: oob_read

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

__device__ __forceinline__ int hash(int key) {
    return key % TABLE_SIZE;
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* del_flags, int num_keys) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_keys) return;

    const int key = keys[tid];
    const int idx = hash(key);

    __shared__ bool shared_del_flags[TABLE_SIZE];

    // Initialize shared memory
    shared_del_flags[idx] = del_flags[idx]; // Shifted by -1 to introduce out-of-bounds read
    __syncthreads();

    if (shared_del_flags[idx]) {
        // Delete entry
        keys[tid] = -1;
        vals[tid] = -1;
        del_flags[tid] = 0;
    }
}
