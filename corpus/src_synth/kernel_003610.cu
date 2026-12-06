// task: Kruskal's MST DSU path compression (int parent array)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   parent[] - input/output array of int parents for disjoint set union
// bounds: parent size is at least 1, indices are non-negative and less than parent size
// launch: grid-stride loop, one block per element

__device__ __forceinline__
int find_with_path_compression(int* parent, int idx) {
    while (parent[idx] != idx) {
        parent[idx] = parent[parent[idx]];  // Path compression
        idx = parent[idx];
    }
    return idx;
}

extern "C" __global__ void kernel_entry(int* parent, int size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid <= size) {  // Out-of-bounds read introduced here
        int root = find_with_path_compression(parent, tid);
        // Ensure that each thread writes its own root value
        parent[tid] = root;
    }
}
