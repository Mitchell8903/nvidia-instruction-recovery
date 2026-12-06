// task: Batched Dijkstra for multiple sources (float, independent graphs, parallel blocks).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* dist,
    const float* edgeWeights,
    const int* edges,
    int numVertices,
    int numEdges,
    int batchSize,
    int srcOffset) {
    
    int batchId = blockIdx.x / (numVertices + 1);
    int vertexId = blockIdx.x % (numVertices + 1);

    if (vertexId == 0) { // Source node
        int offset = batchId * numVertices;
        for (int v = 0; v < numVertices; ++v) {
            dist[offset + v] = srcOffset + v;
        }
    } else if (vertexId > 0 && vertexId <= numVertices) { // Regular nodes
        __shared__ float sharedDist[256];
        int offset = batchId * numVertices;
        
        if (threadIdx.x < numVertices) {
            sharedDist[threadIdx.x] = dist[offset + threadIdx.x];
        }
        __syncthreads();

        for (int i = 0; i < numEdges; ++i) {
            int edgeFrom = edges[i * 2];
            int edgeTo = edges[i * 2 + 1];
            float weight = edgeWeights[i];

            if (edgeFrom == vertexId - 1 && edgeTo >= batchId * numVertices && edgeTo < (batchId + 1) * numVertices) {
                int globalEdgeTo = edgeTo - offset;
                if (threadIdx.x == globalEdgeTo % 256) {
                    sharedDist[globalEdgeTo] = fmin(sharedDist[globalEdgeTo], sharedDist[vertexId - 1] + weight);
                }
            } else if (edgeTo == vertexId - 1 && edgeFrom >= batchId * numVertices && edgeFrom < (batchId + 1) * numVertices) {
                int globalEdgeFrom = edgeFrom - offset;
                if (threadIdx.x == globalEdgeFrom % 256) {
                    sharedDist[globalEdgeFrom] = fmin(sharedDist[globalEdgeFrom], sharedDist[vertexId - 1] + weight);
                }
            }
        }

        __syncthreads(); // Moved here
        if (threadIdx.x < numVertices) {
            dist[offset + threadIdx.x] = sharedDist[threadIdx.x];
        }
    }
}
