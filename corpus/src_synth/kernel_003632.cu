// task: CC with DSU parallel union-find (int component IDs)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dsu_data (pointer to device array of pairs of ints representing edges), 
//         dsu_size (number of elements in dsu_data), 
//         out (pointer to device array for storing component IDs)
// bounds: dsu_data contains valid edge indices (0 <= i < dsu_size) and no duplicates
// launch: grid-stride loop, one thread per element

__device__ int find(int *dsu, int idx) {
    while (dsu[idx] != idx) {
        dsu[idx] = dsu[dsu[idx]];  // Path compression
        idx = dsu[idx];
    }
    return idx;
}

extern "C" __global__ void kernel_entry(int *dsu_data, int dsu_size, int *out) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= dsu_size) return;

    int edge_idx = dsu_data[global_id];
    int root1 = find(dsu_data, edge_idx);
    int root2 = find(dsu_data, edge_idx + 1);

    if (root1 != root2) {
        dsu_data[root2] = root1;
    }

    out[edge_idx] = root1;
}
