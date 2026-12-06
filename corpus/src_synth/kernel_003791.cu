// task: Kruskal's MST with `cuda::cooperative_groups` for DSU synchronization (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edges: input edge list, each entry is an array of three integers [from, to, weight]
// bounds: edges points to a valid array of size num_edges * 3
// launch: grid-stride loop with each thread processing one edge

__device__ int find(int* parent, int i) {
    if (parent[i] == -1)
        return i;
    return find(parent, parent[i]);
}

__device__ void unionSet(int* parent, int x, int y) {
    int xset = find(parent, x);
    int yset = find(parent, y);
    if (xset != yset)
        parent[xset] = yset;
}

extern "C" __global__ void kernel_entry(int* edges, int num_edges, int* mst, int* parent) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (; tid < num_edges; tid += gridDim.x * blockDim.x) {
        int from = edges[tid * 3];
        int to = edges[tid * 3 + 1];
        int weight = edges[tid * 3 + 2];

        if (find(parent, from) != find(parent, to)) {
            mst[tid] = weight;
            unionSet(parent, from, to);
        } else {
            mst[tid] = -1;
        }
    }
}
