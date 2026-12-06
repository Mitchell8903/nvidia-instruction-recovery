// task: DBSCAN: Find connected components in a graph using a parallel Disjoint Set Union (DSU)
// injection_type: oob_read

#include <cuda_runtime.h>

#define MAX_THREADS_PER_BLOCK 256

__device__ int find(int* parent, int i) {
    if (parent[i] != i) {
        parent[i] = find(parent, parent[i]); // Path compression
    }
    return parent[i];
}

__device__ void union_set(int* parent, int x, int y) {
    int rootX = find(parent, x);
    int rootY = find(parent, y);

    if (rootX != rootY) {
        parent[rootX] = rootY; // Union by rank is omitted for simplicity
    }
}

extern "C" __global__ void kernel_entry(int* data, int* parent, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int x = data[tid];
    int y = data[n + tid]; // OOB read here

    union_set(parent, x, y);
}
