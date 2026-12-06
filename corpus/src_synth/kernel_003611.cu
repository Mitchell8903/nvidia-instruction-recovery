// task: Kruskal's MST DSU union by rank/size (int parent array, int rank/size array)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parent (int*), rank (int*), n (int)
// bounds: 0 <= i < n, parent[i] >= 0, rank[i] >= 0
// launch: threads = blocks * threads_per_block, grid size depends on n

__device__ void find(int *parent, int v, int *root) {
    while (v != parent[v]) {
        v = parent[v];
    }
    *root = v;
}

__device__ void union_sets(int *parent, int *rank, int u, int v) {
    int root1, root2;
    find(parent, u, &root1);
    find(parent, v, &root2);

    if (root1 != root2) {
        if (rank[root1] > rank[root2]) {
            parent[root2] = root1; // Removed __syncthreads()
        } else if (rank[root1] < rank[root2]) {
            parent[root1] = root2;
        } else {
            parent[root2] = root1;
            rank[root1]++;
        }
    }
}

extern "C" __global__ void kernel_entry(int *parent, int *rank, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        parent[idx] = idx;
        rank[idx] = 0;
    }
}
