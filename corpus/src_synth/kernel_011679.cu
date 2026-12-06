// task: Linear probing lookup (int key) from shared memory for small table
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - int input key to look up in the table
// bounds: table must be at least 16 elements large, stride must be 16, no padding allowed, keys must be unique
// launch: grid-stride loop over all blocks, each block processes one element

__device__ __forceinline__
int hash(int key) {
    return abs(key % 13);
}

extern "C" __global__ void kernel_entry(const int* table, const int stride, int* result, int* count, const int num_elements) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    int key = tid;
    long long index = hash(key);
    while (__shfl_sync(0xffffffff, table[index], 0) != -1 && __shfl_sync(0xffffffff, index, 0) < stride) {
        if (table[index] == key) {
            *result = 1; // WAW data race: non-atomic write instead of atomicInc
            return;
        }
        index = (index + 1) % stride;
    }
    atomicAdd(count, 1);
}
