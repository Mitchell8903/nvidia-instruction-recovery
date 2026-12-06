// task: Hash table (int key, int val) with __shfl_xor_sync for warp-local operations during linear probing
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys[gridDim.x * blockDim.x], vals[gridDim.x * blockDim.x]
// bounds: keys and vals are at least gridDim.x * blockDim.x in size
// launch: linear probing with __shfl_xor_sync for warp-local operations

__device__ int hash(int key, int capacity) {
    return (key * 2654435761u) % capacity;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* table, int capacity) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int hash_val = hash(keys[tid], capacity);
    int index = hash_val;

    while (true) {
        if (table[index] == 0) {
            table[index] = keys[tid];
            table[index + capacity + 1] = vals[tid]; // OOB WRITE HERE
            break;
        }
        index = __shfl_xor_sync(0xFFFFFFFF, index, 1, blockDim.x);
        if (index == hash_val) {
            // Linear probing overflow
            return;
        }
    }
}
