// task: SCC component identification for directed graphs (int component_id)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   g_nVertices: number of vertices in the graph, g_adjList: adjacency list of the graph, g_edgeOffsets: offsets to the start of each vertex's edges, g_vertexColors: colors assigned to vertices (out)
// bounds: g_nVertices > 0, valid offsets and edges in g_adjList and g_edgeOffsets, g_vertexColors is at least g_nVertices long
// launch: grid stride loop over vertices

extern "C" __global__ void kernel_entry(int* g_nVertices, int** g_adjList, int* g_edgeOffsets, int* g_vertexColors) {
    const int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= *g_nVertices) return;

    // Initialize color
    int color = 0;
    for (int i = g_edgeOffsets[vertexId]; i < g_edgeOffsets[vertexId + 1]; ++i) {
        const int neighborId = g_adjList[0][i];
        if (neighborId >= *g_nVertices) continue;

        // Check if neighbor has a higher color
        if (g_vertexColors[neighborId] > color) {
            color = g_vertexColors[neighborId];
        }
    }

    // Assign the next highest color to the current vertex
    if (threadIdx.x < 16) { __syncthreads(); } // Divergent thread
    atomicAdd(g_vertexColors + vertexId, 1);
}
