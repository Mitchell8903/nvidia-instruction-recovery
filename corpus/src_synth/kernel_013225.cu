// task: Calculate face normals from triangle mesh (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   triangle_mesh - pointer to an array of float3 vertices, num_triangles - number of triangles in the mesh
// bounds: triangle_mesh points to a valid memory location with enough elements to represent num_triangles * 3 floats
// launch: grid-stride loop, one block per triangle

extern "C" __global__ void kernel_entry(float* triangle_mesh, float* normals, int num_triangles) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_triangles) return;

    const int v0_idx = tid * 3;
    const int v1_idx = v0_idx + 1;
    const int v2_idx = v0_idx + 2;

    float3 v0 = {triangle_mesh[v0_idx], triangle_mesh[v0_idx + 1], triangle_mesh[v0_idx + 2]};
    float3 v1 = {triangle_mesh[v1_idx], triangle_mesh[v1_idx + 1], triangle_mesh[v1_idx + 2]};
    float3 v2 = {triangle_mesh[v2_idx], triangle_mesh[v2_idx + 1], triangle_mesh[v2_idx + 2]};

    float3 edge1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 edge2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);

    float3 normal = make_float3(
        edge1.y * edge2.z - edge1.z * edge2.y,
        edge1.z * edge2.x - edge1.x * edge2.z,
        edge1.x * edge2.y - edge1.y * edge2.x
    );

    // Normalize the normal vector
    float len = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    if (len > 0.0f) {
        normal = make_float3(normal.x / len, normal.y / len, normal.z / len);
    }

    // Store the normal in the output array
    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier
    normals[tid] = normal.x;
    normals[tid + num_triangles] = normal.y;
    normals[tid + 2 * num_triangles] = normal.z;
}
