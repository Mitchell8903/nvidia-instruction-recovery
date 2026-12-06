// task: Kruskal's MST Disjoint Set Union (DSU) find operation (int parent array)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p - parent array of DSU
// bounds: 0 <= i < N, where N is the number of elements in the DSU
// launch: at least one block with a thread for each element

__device__ int find(int* p, int u) {
    while (p[u] != u) {
        u = p[u];
    }
    return u;
}

extern "C" __global__ void kernel_entry(int* p, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Missing sync: thread may read p[idx] before write is complete
        p[idx] = find(p, idx);
    }
}
