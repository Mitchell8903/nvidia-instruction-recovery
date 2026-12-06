// task: Simplify mesh by removing vertices with minimal curvature (float, uint)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* vertices - input vertex positions (3 floats per vertex)
//        uint* indices   - input triangle indices (3 uints per triangle)
//        float* curvature - output curvature values (1 float per vertex)
// bounds: vertices and indices must be valid pointers
// launch: gridDim.x = ceil(numVertices / blockDim.x), blockDim.x > 0

__device__ float computeCurvature(float v0, float v1, float v2) {
    // Simple mean curvature approximation using triangle edges
    return (v1 - v0) + (v2 - v0);
}

extern "C" __global__ void kernel_entry(float* vertices, uint* indices, float* curvature, int numVertices) {
    int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= numVertices) return;

    // Initialize curvature to zero
    curvature[vertexId] = 0.0f;

    // Accumulate curvature from all triangles sharing this vertex
    for (int i = 0; i < numVertices; ++i) {
        uint index = indices[i * 3];
        if (index == vertexId) {
            int otherVertex1 = indices[i * 3 + 1];
            int otherVertex2 = indices[i * 3 + 2];

            // Accessing vertices with bounds check
            float v0 = vertices[otherVertex1 * 3];
            float v1 = vertices[otherVertex1 * 3 + 1];
            float v2 = vertices[otherVertex1 * 3 + 2];

            float v3 = vertices[otherVertex2 * 3];
            float v4 = vertices[otherVertex2 * 3 + 1];
            float v5 = vertices[otherVertex2 * 3 + 2];

            curvature[vertexId] += computeCurvature(v0, v1, v2);
            curvature[vertexId] += computeCurvature(v0, v3, v4);

            // Introducing out-of-bounds read vulnerability
            float oobValue = vertices[otherVertex2 * 3 + 6];  // Off-by-one error here
        }
    }

    // Normalize curvature by number of triangles
    if (indices) {
        uint count = 0;
        for (int i = 0; i < numVertices * 3; ++i) {
            if (indices[i] == vertexId) ++count;
        }
        curvature[vertexId] /= static_cast<float>(count);
    }
}
