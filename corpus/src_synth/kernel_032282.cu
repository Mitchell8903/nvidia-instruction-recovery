// task: Identify redundant links in network (int, MST check, Kruskal's variant).
// injection_type: raw_data_race

// args:   edges: array of int, each representing an edge with two nodes (source, destination)
// bounds: edges has at least 2 elements, number of edges is less than the product of grid size and block size
// launch: gridDim.x * blockDim.x should be greater than or equal to the number of edges

#include <cuda_runtime.h>

__device__ int find(int* parent, int i) {
    if (parent[i] == -1)
        return i;
    return find(parent, parent[i]);
}

__device__ void union_set(int* parent, int x, int y) {
    int rootX = find(parent, x);
    int rootY = find(parent, y);

    if (rootX != rootY) {
        parent[rootY] = rootX;
    }
}

extern "C" __global__ void kernel_entry(int* edges, int numEdges, int* result) {
    extern __shared__ int shared_parent[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid >= numEdges)
        return;

    int x = edges[tid * 2];
    int y = edges[tid * 2 + 1];

    int* parent = &shared_parent[blockIdx.x * blockDim.x];

    // Initialize parent array for each block
    for (int i = threadIdx.x; i < blockDim.x; ++i) {
        parent[i] = -1;
    }

    int rootX = find(parent, x);
    int rootY = find(parent, y);

    if (rootX != rootY) {
        union_set(parent, rootX, rootY);
        result[tid] = 1; // Edge is part of MST
    } else {
        result[tid] = 0; // Edge is redundant
    }
}
