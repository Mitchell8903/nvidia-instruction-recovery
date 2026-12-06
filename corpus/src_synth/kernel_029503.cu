// task: Refine collision detection by checking adjacent triangles (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (positions of vertices), tri (indices of triangles)
// bounds: pos and tri arrays are valid for 0 <= i < numVertices and 0 <= j < numTriangles * 3
// launch: grid size is (numTriangles / blockDim.x + 1) x 1, block size is blockDim.x x 1

extern "C" __global__ void kernel_entry(const float* pos, const int* tri, bool* collisions) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    int triangleIndex = tid / 3;
    int vertex0 = tri[triangleIndex * 3];
    int vertex1 = tri[triangleIndex * 3 + 1];
    int vertex2 = tri[triangleIndex * 3 + 2];

    float3 v0 = {pos[vertex0 * 3], pos[vertex0 * 3 + 1], pos[vertex0 * 3 + 2]};
    float3 v1 = {pos[vertex1 * 3], pos[vertex1 * 3 + 1], pos[vertex1 * 3 + 2]};
    float3 v2 = {pos[vertex2 * 3], pos[vertex2 * 3 + 1], pos[vertex2 * 3 + 2]};

    if (triangleIndex < gridDim.x * blockDim.x - 1) {
        int nextTriangleIndex = triangleIndex + 1;
        int nextVertex0 = tri[nextTriangleIndex * 3];
        int nextVertex1 = tri[nextTriangleIndex * 3 + 1];
        int nextVertex2 = tri[nextTriangleIndex * 3 + 2];

        float3 nv0 = {pos[nextVertex0 * 3], pos[nextVertex0 * 3 + 1], pos[nextVertex0 * 3 + 2]};
        float3 nv1 = {pos[nextVertex1 * 3], pos[nextVertex1 * 3 + 1], pos[nextVertex1 * 3 + 2]};
        float3 nv2 = {pos[nextVertex2 * 3], pos[nextVertex2 * 3 + 1], pos[nextVertex2 * 3 + 2]};

        collisions[tid] = false;

        // Simple AABB intersection check for adjacent triangles
        if (v0.x < nv2.x && v0.y < nv2.y && v0.z < nv2.z &&
            v1.x < nv2.x && v1.y < nv2.y && v1.z < nv2.z &&
            v2.x < nv2.x && v2.y < nv2.y && v2.z < nv2.z) {
            collisions[tid] = true;
        }
    }

    collisions[tid] = false;  // Missing __syncthreads() here
}
