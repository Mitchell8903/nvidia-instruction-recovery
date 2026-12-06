// task: Kruskal's MST edge selection with boolean flags (bool selected)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   edges: input array of edge weights, sorted by weight
//         nedges: number of edges
//         selected: output array of boolean flags indicating if an edge is in MST
// bounds: nedges >= 1
// launch: (nedges + blockDim.x - 1) / blockDim.x

__device__ int find(int u, int* parent) {
    while (parent[u] != u) {
        u = parent[u];
    }
    return u;
}

extern "C" __global__ void kernel_entry(const float* edges, const int nedges, bool* selected, int* parent) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nedges) return;

    int u = edges[idx] * 100; // Assuming unique and positive edge weights
    int v = edges[idx + 1] * 100; // Assuming unique and positive edge weights
    int pu = find(u, parent);
    int pv = find(v, parent);

    if (pu != pv) {
        selected[idx] = true;
        parent[pu] = pv;
    } else {
        selected[idx] = false;
    }

    __syncthreads(); // Introduce divergence by moving the barrier inside an if
}
