// task: Membership test for int array where lookup table is in shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr: input array of integers to test membership against, size: number of elements in arr, target: integer value to look up, result: output 1 if found, 0 otherwise
// bounds: arr is at least size elements long, size > 0
// launch: grid-stride loop with at least one block and one thread

__device__ __forceinline__ bool contains(int* arr, int size, int target) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && arr[idx] == target) return true;
    return false;
}

extern "C" __global__ void kernel_entry(int* arr, int size, int target, char* result) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Shared memory for lookup table
    extern __shared__ int shared_table[];

    if (gid < size) {
        shared_table[tid] = arr[gid];
    }

    // Missing syncthreads here

    char found = 0;
    for (int i = 0; i < blockDim.x && gid + i < size; ++i) {
        found |= contains(&shared_table[i], blockDim.x, target);
    }

    if (tid == 0) {
        result[blockIdx.x] = found ? 1 : 0;
    }
}
