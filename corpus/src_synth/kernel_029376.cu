// task: Compute per-face normals for triangle mesh (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vertices: pointer to vertex positions (float3), numVertices: number of vertices, faces: pointer to face indices (int3), numFaces: number of faces, normals: output buffer for face normals (float3)
// bounds: vertices and faces are valid pointers, 0 <= i < numVertices, 0 <= j < numFaces
// launch: grid-stride loop with blocks of size (16, 8, 1), blocks per grid determined by ceil(numFaces / 128.0)

extern "C" __global__ void kernel_entry(const float* vertices, int numVertices, const int* faces, int numFaces, float3* normals) {
    int faceIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (faceIndex >= numFaces) return;

    int v1Index = faces[faceIndex * 3];
    int v2Index = faces[faceIndex * 3 + 1];
    int v3Index = faces[faceIndex * 3 + 2];

    float3 v1 = {vertices[v1Index * 3], vertices[v1Index * 3 + 1], vertices[v1Index * 3 + 2]};
    float3 v2 = {vertices[v2Index * 3], vertices[v2Index * 3 + 1], vertices[v2Index * 3 + 2]};
    float3 v3 = {vertices[v3Index * 3], vertices[v3Index * 3 + 1], vertices[v3Index * 3 + 2]};

    float3 edge1 = make_float3(v2.x - v1.x, v2.y - v1.y, v2.z - v1.z);
    float3 edge2 = make_float3(v3.x - v1.x, v3.y - v1.y, v3.z - v1.z);

    float3 normal = make_float3(edge1.y * edge2.z - edge1.z * edge2.y,
                               edge1.z * edge2.x - edge1.x * edge2.z,
                               edge1.x * edge2.y - edge1.y * edge2.x);
    float length = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);

    if (length > 0.0f) {
        normals[faceIndex] = make_float3(normal.x / length, normal.y / length, normal.z / length);
    } else {
        normals[faceIndex] = make_float3(0.0f, 0.0f, 0.0f);
    }
}
