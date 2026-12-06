// task: Determine if a point is inside a convex mesh (float3 point, float3 mesh_vertices, int3 mesh_indices, double precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3 point, float3* mesh_vertices, int3* mesh_indices, double* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (tid == 0) {
        // Initialize result
        result[bid] = 0.0;
    }

    const float3 v1 = mesh_vertices[mesh_indices[bid].x];
    const float3 v2 = mesh_vertices[mesh_indices[bid].y];
    const float3 v3 = mesh_vertices[mesh_indices[bid].z];

    // Calculate vectors
    float3 v2v1 = {v2.x - v1.x, v2.y - v1.y, v2.z - v1.z};
    float3 v3v1 = {v3.x - v1.x, v3.y - v1.y, v3.z - v1.z};
    float3 p1p2 = {point.x - v1.x, point.y - v1.y, point.z - v1.z};

    // Calculate dot products
    double dot1 = v2v1.x * p1p2.x + v2v1.y * p1p2.y + v2v1.z * p1p2.z;
    double dot2 = v3v1.x * p1p2.x + v3v1.y * p1p2.y + v3v1.z * p1p2.z;

    // Check if point is inside the triangle
    if (dot1 >= 0.0 && dot2 <= 0.0) {
        result[bid] = 1.0;
    }
}
