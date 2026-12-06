// task: Perform a union-find operation for protein grouping (int, cooperative groups)
// injection_type: safe

#include <cuda_runtime.h>

// args:   parent_ids: array of parent IDs, size N
// bounds: N is the total number of elements
// launch: gridDim.x * blockDim.x >= N

__device__ int find(int* parent_ids, int index) {
    while (parent_ids[index] != index) {
        index = parent_ids[index];
    }
    return index;
}

extern "C" __global__ void kernel_entry(int* parent_ids, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    int root = find(parent_ids, idx);
    parent_ids[idx] = root;
}
