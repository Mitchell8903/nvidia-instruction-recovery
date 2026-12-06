// task: Compute distance of each float3 vertex to a given implicit surface
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vertices - input array of float3 vertices (in global memory)
//         numVertices - number of vertices (int, in constant memory)
//         surfacePoint - point defining the implicit surface (float3, in constant memory)
// bounds: numVertices > 0
// launch: threadsPerBlock multiple of 16; gridDim.x * blockDim.x >= numVertices

extern "C" __global__ void kernel_entry(float3* vertices, int numVertices, float3 surfacePoint) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    float3 vertex = vertices[idx];
    float dx = vertex.x - surfacePoint.x;
    float dy = vertex.y - surfacePoint.y;
    float dz = vertex.z - surfacePoint.z;
    float distance = sqrt(dx * dx + dy * dy + dz * dz);

    // Output the distance (for simplicity, writing to global memory)
    vertices[idx].x = distance; // WAR vulnerability: missing __syncthreads()
}
