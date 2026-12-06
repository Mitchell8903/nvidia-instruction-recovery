// task: Smooth mesh boundaries independently of interior vertices (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputMesh: Pointer to the array of float3 vertices.
// bounds: The number of vertices is a positive integer and known at compile time.
// launch: Grid size should be (numVertices / blockDim.x + 1) for even division, or round up.

extern "C" __global__ void kernel_entry(float3* inputMesh, int numVertices) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < numVertices) {
        float3 currentVertex = inputMesh[index];
        float3 leftVertex = (index > 0) ? inputMesh[index - 1] : currentVertex;
        float3 rightVertex = (index < numVertices - 1) ? inputMesh[index + 1] : currentVertex;

        // Remove __syncthreads() to introduce WAR race
        // Smooth the boundary by averaging with neighbors
        inputMesh[index].x = (currentVertex.x + leftVertex.x + rightVertex.x) / 3.0f;
        inputMesh[index].y = (currentVertex.y + leftVertex.y + rightVertex.y) / 3.0f;
        inputMesh[index].z = (currentVertex.z + leftVertex.z + rightVertex.z) / 3.0f;

        // Intentionally remove __syncthreads() here to introduce WAR race
    }
}
