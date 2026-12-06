// task: Compute the minimum and maximum Z-depth for each triangle relative to a camera (float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vertices: pointer to vertex data [3 * numVertices], floats (3 per vertex)
// bounds: numVertices > 0, vertices is aligned to 16 bytes
// launch: grid-stride loop over triangles, block size up to 256
extern "C" __global__ void kernel_entry(float* minZ, float* maxZ, const float* vertices) {
    const int triangleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (triangleIndex >= gridDim.x * blockDim.x / 3) return; // Ensure we do not exceed the number of triangles

    const int vertexIndex1 = triangleIndex * 9;
    const int vertexIndex2 = vertexIndex1 + 3;
    const int vertexIndex3 = vertexIndex1 + 6;

    float z1 = vertices[vertexIndex1 + 2];
    float z2 = vertices[vertexIndex2 + 2];
    float z3 = vertices[vertexIndex3 + 2];

    __shared__ float sharedMin[256];
    __shared__ float sharedMax[256];

    sharedMin[threadIdx.x] = z1;
    sharedMax[threadIdx.x] = z1;
    __syncthreads();

    for (int i = threadIdx.x; i < 3; i += blockDim.x) {
        if (i == 0) continue; // Already set by the first thread
        float z = vertices[vertexIndex1 + i * 3 + 2];
        sharedMin[threadIdx.x] = min(sharedMin[threadIdx.x], z);
        sharedMax[threadIdx.x] = max(sharedMax[threadIdx.x], z);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedMin[threadIdx.x] = min(sharedMin[threadIdx.x], sharedMin[threadIdx.x + s]);
            sharedMax[threadIdx.x] = max(sharedMax[threadIdx.x], sharedMax[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        minZ[blockIdx.x] = sharedMin[0];
        maxZ[blockIdx.x] = sharedMax[0];
    }
}
