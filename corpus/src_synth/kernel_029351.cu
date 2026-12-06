// task: Set boundary vertex flags (bool) based on shared memory edge list
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vertices: char* - pointer to vertex data array
// bounds: vertices is a valid pointer to an array of at least numVertices elements
// launch: blockDim.x * gridDim.x >= numVertices

__device__ void setBoundaryVertexFlags(char* vertices, bool* boundaryFlags, int vertexId, int* edgeList, int edgeCount) {
    __shared__ int sharedEdgeList[256];
    
    // Load the edge list into shared memory
    int tid = threadIdx.x;
    if (tid < edgeCount) {
        sharedEdgeList[tid] = edgeList[tid];
    }
    __syncthreads();

    // Determine if the vertex is a boundary vertex
    bool isBoundary = false;
    for (int i = 0; i < edgeCount && !isBoundary; ++i) {
        int neighborId = sharedEdgeList[i];
        if (neighborId == vertexId) {
            isBoundary = true;
        }
    }
    
    // Set the boundary flag for the vertex
    boundaryFlags[vertexId] = isBoundary;
}

extern "C" __global__ void kernel_entry(char* vertices, bool* boundaryFlags, int numVertices, int* edgeList, int edgeCount) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vertexId < numVertices) {
        setBoundaryVertexFlags(vertices, boundaryFlags, vertexId, edgeList, edgeCount);
    }
}
