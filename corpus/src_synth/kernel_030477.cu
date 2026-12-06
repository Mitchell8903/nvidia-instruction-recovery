// task: CEM mesh element centroid calculation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input vertex positions (float4), numVertices: number of vertices (int)
// bounds: vertices is properly allocated and contains at least numVertices elements
// launch: gridDim.x * blockDim.x should be equal to or greater than numVertices

__device__ float3 calculateCentroid(float4* vertices, int index) {
    return make_float3(vertices[index].x, vertices[index].y, vertices[index].z);
}

extern "C" __global__ void kernel_entry(float4* vertices, float3* centroids, int numVertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    centroids[idx] = calculateCentroid(vertices, idx + 1); // Injected out-of-bounds read
}
