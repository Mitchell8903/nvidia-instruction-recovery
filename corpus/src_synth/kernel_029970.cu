// task: Generate new triangles using shared memory for hole boundary edges (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputVertices: Input vertices of the mesh (float3), numVertices: Number of vertices, outputTriangles: Output triangles (int3), numTriangles: Number of triangles
// bounds: None
// launch: One block per triangle

extern "C" __global__ void kernel_entry(float3* inputVertices, int numVertices, int3* outputTriangles, int numTriangles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid >= numTriangles) return;

    int3 triangle = outputTriangles[bid];
    int a = triangle.x, b = triangle.y, c = triangle.z;

    __shared__ float2 edges[3];

    edges[tid] = make_float2(inputVertices[a].y - inputVertices[c].y, inputVertices[a].x - inputVertices[c].x);
    __syncthreads();

    if (tid == 0) {
        outputTriangles[bid].x = a;
        outputTriangles[bid].y = b; // OOB write: changed from bid to bid + 1
        outputTriangles[bid].z = c;
    }

    __syncthreads();
}
