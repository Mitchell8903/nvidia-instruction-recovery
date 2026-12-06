// task: Compute per-vertex attributes using shared memory cache for triangle data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vertices (float3*), triangles (int[3]*), numVertices (int), numTriangles (int)
// bounds: numVertices >= 0, numTriangles >= 0
// launch: grid stride loop over triangles, each block processes multiple triangles

extern "C" __global__ void kernel_entry(float3* vertices, int* triangles, float* output, int numVertices, int numTriangles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    // Shared memory for vertex positions
    __shared__ float3 sharedVertices[128];

    // Load vertices into shared memory
    if (tid < 9 * numVertices) {
        int vid = tid / 9;
        if (vid < numVertices) {
            int vid3 = vid * 3;
            sharedVertices[tid] = make_float3(vertices[vid3].x, vertices[vid3 + 1].y, vertices[vid3 + 2].z);
        }
    }
    
    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); }

    // Process triangles
    for (int triId = bid * blockDim.x + tid; triId < numTriangles; triId += gridDim.x * blockDim.x) {
        int v0 = triangles[triId * 3];
        int v1 = triangles[triId * 3 + 1];
        int v2 = triangles[triId * 3 + 2];

        float3 v0s = sharedVertices[v0 * 3];
        float3 v1s = sharedVertices[v1 * 3];
        float3 v2s = sharedVertices[v2 * 3];

        // Example: compute average vertex position
        output[triId] = (v0s.x + v1s.x + v2s.x) / 3.0f +
                        (v0s.y + v1s.y + v2s.y) / 3.0f +
                        (v0s.z + v1s.z + v2s.z) / 3.0f;
    }
}
