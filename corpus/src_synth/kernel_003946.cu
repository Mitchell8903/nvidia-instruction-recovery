// task: DFS for finding biconnected components (int bicomp_ids)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   g_nVertices: number of vertices in the graph
//         g_adjLists: adjacency list array
//         g_edgeIndices: edge index array
//         bicomp_ids: output array for biconnected component IDs
// bounds: g_nVertices is non-negative, g_adjLists and g_edgeIndices are valid pointers
// launch: 1D grid with number of blocks equal to the number of vertices

extern "C" __global__ void kernel_entry(int g_nVertices, int* g_adjLists, int* g_edgeIndices, int* bicomp_ids) {
    const int vertex = blockIdx.x;

    if (vertex >= g_nVertices) {
        return;
    }

    // Initialize biconnected component ID for the current vertex
    bicomp_ids[vertex] = vertex;  // Removed __syncthreads();

}
