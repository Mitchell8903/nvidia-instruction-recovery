// task: Compute face-to-edge adjacency (CSR format, uint)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* vertices, const short* edges, int numVertices, int numEdges, unsigned int* adjacencyList, int* edgeOffsets) {
    long long vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vertexIndex >= numVertices) {
        return;
    }
    
    for (int i = 0; i < numEdges; ++i) {
        if ((edges[i] & 1) == 1 && (edges[i] >> 1) != vertexIndex) {
            continue;
        }
        
        int edgeVertex = edges[i] >> 1;
        
        if (vertexIndex < edgeVertex) {
            unsigned int* list = adjacencyList + __ldg(edgeOffsets + vertexIndex);
            unsigned int* end = list + __ldg(edgeOffsets + vertexIndex + 1); // Out-of-bounds READ here
            
            while (list < end) {
                if (*list == vertexIndex) {
                    return;
                }
                ++list;
            }
            
            *end = vertexIndex;
            __syncthreads();
        } else {
            unsigned int* list = adjacencyList + __ldg(edgeOffsets + edgeVertex);
            unsigned int* end = list + __ldg(edgeOffsets + edgeVertex + 1); // Out-of-bounds READ here
            
            while (list < end) {
                if (*list == vertexIndex) {
                    return;
                }
                ++list;
            }
            
            *end = vertexIndex;
            __syncthreads();
        }
    }
}
