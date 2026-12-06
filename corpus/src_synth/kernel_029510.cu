// task: Build half-edge data structure for a manifold mesh (uint, in-place update)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input vertex array of size numVertices * 3
// bounds: numVertices > 0, vertices are in global memory
// launch: grid-stride loop over vertices

extern "C" __global__ void kernel_entry(
    const uint* vertices,
    uint* halfEdges,
    int numVertices) {
    
    int vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexIndex >= numVertices) return;

    // Each vertex has 2 half-edges
    for (int i = 0; i <= 2; ++i) { // Change this to introduce out-of-bounds read
        halfEdges[vertexIndex * 2 + i] = UINT_MAX; // Initialize to invalid value
    }
}
