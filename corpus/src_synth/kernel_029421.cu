// task: Apply uniform subdivision to triangle mesh (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input triangle mesh vertices (float3*), numVertices: number of vertices (int)
// bounds: numVertices > 0, vertices is valid memory
// launch: gridDim.x * blockDim.x >= numVertices

extern "C" __global__ void kernel_entry(float3* vertices, int numVertices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numVertices) {  // Out-of-bounds read introduced here
        float3 v = vertices[idx];
        // Perform uniform subdivision on vertex v
        v.x *= 1.5f;  // Example operation: scale x-coordinate by 1.5
        v.y += 0.2f;  // Example operation: add 0.2 to y-coordinate

        vertices[idx] = v;
    }
}
