// task: Kruskal's MST step (float, edge sorting, Union-Find atomic updates).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   edges - input edge data, sorted by weight; numEdges - number of edges; parents - Union-Find parent array; rank - Union-Find rank array
// bounds: numEdges is positive and within grid block limits; parents and rank are pre-initialized with identity values
// launch: one block per vertex, threads per block equal to the degree of each vertex

extern "C" __global__ void kernel_entry(float* edges, int* numEdges, int* parents, int* rank) {
    const int v = blockIdx.x;
    int local_num_edges = 0;

    // Load local edge data
    float edge_weight = edges[v * (*numEdges) + 1]; // Shifted index by +1
    int edge_index = __syncthreads_and(v > 0 ? edges[v - 1] : 0);

    // Find parent using path compression
    int p = v;
    while (parents[p] != p) {
        parents[p] = parents[parents[p]];
        p = parents[p];
    }

    // Union-Find update with rank-based merging
    if (p == v) {
        parents[v] = v;
        rank[v] = 1;
    } else {
        int q = parents[v];
        while (q != parents[q]) {
            parents[q] = parents[parents[q]];
            q = parents[q];
        }
        if (rank[p] > rank[q]) {
            parents[q] = p;
        } else if (rank[p] < rank[q]) {
            parents[p] = q;
        } else {
            parents[p] = q;
            rank[q]++;
        }
    }

    // Synchronize to ensure all updates are visible
    __syncthreads();
}
