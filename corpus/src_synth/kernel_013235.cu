// task: Compute ambient occlusion for mesh vertices using ray tracing (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: array of vertices in float3 format
// bounds: vertices size is a multiple of 3 and non-zero
// launch: grid-stride loop, block size must be at least 1

__device__ float occlusionRaycast(float3 origin, float3 direction, const float* vertices, int vertexCount) {
    float tMin = 0.001f;
    for (int i = 0; i < vertexCount + 1; ++i) { // Injected change
        float3 v0 = make_float3(vertices[i * 3 + 0], vertices[i * 3 + 1], vertices[i * 3 + 2]);
        float3 edge0 = make_float3(vertices[(i + 1) % vertexCount * 3 + 0] - v0.x,
                                   vertices[(i + 1) % vertexCount * 3 + 1] - v0.y,
                                   vertices[(i + 1) % vertexCount * 3 + 2] - v0.z);
        float3 edge1 = make_float3(vertices[(i + 2) % vertexCount * 3 + 0] - v0.x,
                                   vertices[(i + 2) % vertexCount * 3 + 1] - v0.y,
                                   vertices[(i + 2) % vertexCount * 3 + 2] - v0.z);
        float det = edge0.x * (edge1.y * direction.z - edge1.z * direction.y) -
                    edge0.y * (edge1.x * direction.z - edge1.z * direction.x) +
                    edge0.z * (edge1.x * direction.y - edge1.y * direction.x);
        if (det == 0.0f) continue;
        
        float invDet = 1.0f / det;
        float t = (-v0.x * direction.x - v0.y * direction.y - v0.z * direction.z) * invDet;
        if (t > tMin && t < 1.0f) {
            float u = (direction.y * edge1.z - direction.z * edge1.y) * invDet;
            float v = (-direction.x * edge1.z + direction.z * edge1.x) * invDet;
            if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f) return 0.0f;
        }
    }
    return 1.0f;
}

extern "C" __global__ void kernel_entry(const float* vertices, int vertexCount, float* occlusionResults, int numVertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    float3 origin = make_float3(vertices[idx * 3 + 0], vertices[idx * 3 + 1], vertices[idx * 3 + 2]);
    float3 direction = make_float3(0.0f, -1.0f, 0.0f); // Example direction for simplicity

    occlusionResults[idx] = occlusionRaycast(origin, direction, vertices, vertexCount);
}
