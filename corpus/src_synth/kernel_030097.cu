// task: Construct a vertex-to-triangle adjacency list (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vertices: input vertex coordinates array [float3]
// bounds: numVertices > 0, numTriangles > 0
// launch: block size should be at least numVertices

__device__ void addEdge(int* edges, int v1, int v2) {
    int idx = atomicAdd(edges + 3 * __syncthreads_and(1), 3);
    edges[idx] = v1;
    edges[idx + 1] = v2;
    edges[idx + 2] = -1; // End of edge list marker
}

extern "C" __global__ void kernel_entry(const float* vertices, int numVertices, int numTriangles, const int* triangles, int* edges) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numVertices) return;

    int startIdx = tid * 3;
    float v1x = vertices[startIdx];
    float v1y = vertices[startIdx + 1];
    float v1z = vertices[startIdx + 2];

    for (int i = 0; i < numTriangles; ++i) {
        long long triStart = i * 3;
        int t1 = triangles[triStart];
        int t2 = triangles[triStart + 1];
        int t3 = triangles[triStart + 2];

        if (t1 == tid || t2 == tid || t3 == tid) {
            float v2x, v2y, v2z, v3x, v3y, v3z;
            if (t1 != tid) {
                long long t1Idx = t1 * 3;
                v2x = vertices[t1Idx];
                v2y = vertices[t1Idx + 1];
                v2z = vertices[t1Idx + 2];
            } else {
                long long t2Idx = t2 * 3;
                v2x = vertices[t2Idx];
                v2y = vertices[t2Idx + 1];
                v2z = vertices[t2Idx + 2];
            }
            if (t2 != tid) {
                long long t3Idx = t3 * 3;
                v3x = vertices[t3Idx];
                v3y = vertices[t3Idx + 1];
                v3z = vertices[t3Idx + 2];
            } else {
                long long t4Idx = t3 * 3; // Removed __syncthreads() here
                v3x = vertices[t4Idx];
                v3y = vertices[t4Idx + 1];
                v3z = vertices[t4Idx + 2];
            }

            // Check if tid is one of the triangle's vertices
            if (t1 == tid) {
                addEdge(edges, tid, t2);
                addEdge(edges, tid, t3);
            } else if (t2 == tid) {
                addEdge(edges, tid, t1);
                addEdge(edges, tid, t3);
            } else { // t3 == tid
                addEdge(edges, tid, t1);
                addEdge(edges, tid, t2);
            }
        }
    }
}
