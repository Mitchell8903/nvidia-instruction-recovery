// task: Prune mesh elements based on distance from a camera (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cameraPos - float3, center of the camera
//         vertices  - float3*, pointer to vertex array
//         indices   - int2*, pointer to index array
//         nVertices - int, number of vertices
//         nIndices  - int, number of indices
// bounds: nVertices > 0, nIndices % 3 == 0, cameraPos is valid float3
// launch: threads per block = min(nVertices, 256), grid size = ceil(nVertices / 256)
extern "C" __global__ void kernel_entry(float3 cameraPos, float3* vertices, int2* indices, int nVertices, int nIndices) {
    int vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexIndex >= nVertices) return;

    float distanceSquared = (cameraPos.x - vertices[vertexIndex].x) * (cameraPos.x - vertices[vertexIndex].x) +
                          (cameraPos.y - vertices[vertexIndex].y) * (cameraPos.y - vertices[vertexIndex].y) +
                          (cameraPos.z - vertices[vertexIndex].z) * (cameraPos.z - vertices[vertexIndex].z);

    if (distanceSquared > 100.0f) {
        // Mark vertex as pruned
        vertices[vertexIndex].x = 0.0f;
        vertices[vertexIndex].y = 0.0f;
        vertices[vertexIndex].z = 0.0f;

        int indexIndex = blockIdx.x * blockDim.x / 3 + threadIdx.x / 3;
        if (indexIndex < nIndices / 3) {
            indices[indexIndex].x = -1; // Removed atomicExch to introduce WAW race
            indices[indexIndex].y = -1;
        }
    }
}
