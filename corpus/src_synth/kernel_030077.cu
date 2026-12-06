// task: Perform edge flip for `int` indices and update triangle data structures
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: input edges, triangles: output triangles, idx: edge index to flip
// bounds: edges must be at least 3 elements long, triangles must have space for at least 4 elements
// launch: grid stride loop with blockIdx.x * blockDim.x + threadIdx.x < number of edges

__device__ void updateTriangle(int* triangles, int baseIdx, int newEdge) {
    if (baseIdx >= 0 && baseIdx + 2 <= 3) { // Change to baseIdx + 2 <= 3
        triangles[baseIdx] = newEdge;
        triangles[baseIdx + 1] = triangles[baseIdx + 3];
        triangles[baseIdx + 2] = triangles[baseIdx + 4];
    }
}

extern "C" __global__ void kernel_entry(int* edges, int* triangles, int idx) {
    long long edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex < idx) {
        return;
    }

    // Perform edge flip
    int edge1 = edges[edgeIndex];
    int edge2 = edges[edgeIndex + 1];

    // Find the indices of the triangles that contain the edge
    int triIdx1, triIdx2 = -1;
    for (int i = 0; i < 4 && triIdx2 == -1; ++i) {
        if (triangles[i] == edge1) {
            triIdx1 = i;
        } else if (triangles[i] == edge2) {
            triIdx2 = i;
        }
    }

    // Update the triangles
    if (triIdx1 != -1 && triIdx2 != -1) {
        updateTriangle(triangles, triIdx1, edge2);
        updateTriangle(triangles, triIdx2, edge1);
    }
}
