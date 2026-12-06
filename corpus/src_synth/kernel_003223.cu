// task: Generate path segments for a vertex connection and merging (VCM) algorithm (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vertices: input array of vertices, each with 3 float coordinates
//         edges: input array of edge indices, each with 2 int indices
//         numVertices: number of vertices in the graph
//         numEdges: number of edges in the graph
//         pathSegments: output array to store the path segments
// bounds: vertices must be at least numVertices long
//         edges must be at least numEdges long
// launch: gridDim.x * blockDim.x >= numEdges

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float* vertices, int* edges, int numVertices, int numEdges, float3* pathSegments) {
    long long edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex >= numEdges) return;

    int v1 = edges[edgeIndex * 2];
    int v2 = edges[edgeIndex * 2 + 1];

    if (v1 < 0 || v1 >= numVertices || v2 < 0 || v2 >= numVertices) return;

    float3 vertex1 = {vertices[v1 * 3], vertices[v1 * 3 + 1], vertices[v1 * 3 + 2]};
    float3 vertex2 = {vertices[v2 * 3], vertices[v2 * 3 + 1], vertices[v2 * 3 + 2]};

    pathSegments[edgeIndex] = make_float3(distance(vertex1, vertex2), v1, v2);
}
