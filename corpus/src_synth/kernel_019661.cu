// task: Compute vertex-face normals for a mesh (float3).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices: input vertex positions (float3)
//         faces:  input face indices (int3)
//         norms:  output face normals (float3)
// bounds: each vertex is used by at least one face, no overflow in index arithmetic
// launch: threads per block is a multiple of 3, grid size covers all unique faces

__device__ float3 cross(float3 v1, float3 v2) {
    return make_float3(
        v1.y * v2.z - v1.z * v2.y,
        v1.z * v2.x - v1.x * v2.z,
        v1.x * v2.y - v1.y * v2.x
    );
}

__device__ float3 normalize(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len == 0.0f) return make_float3(0.0f, 0.0f, 1.0f); // avoid division by zero
    return make_float3(v.x / len, v.y / len, v.z / len);
}

extern "C" __global__ void kernel_entry(float3* vertices, int3* faces, float3* norms) {
    int faceIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (faceIndex >= gridDim.x * blockDim.x) return;

    int3 f = faces[faceIndex];
    float3 v0 = vertices[f.x];
    float3 v1 = vertices[f.y];
    float3 v2 = vertices[f.z];

    float3 edge1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 edge2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);

    float3 normal = cross(edge1, edge2);
    norms[faceIndex] = normalize(normal); // WAW race here
}
