// task: Compute normal vectors for cloth triangles (float3 v0,v1,v2, float3 triangle_normal output)
// injection_type: waw_data_race

// args:   v0, v1, v2 - vertices of the triangle; triangle_normal - output normal vector
// bounds: None assumed.
// launch: [1, 1, 1] with one block processing one triangle.

#include <cuda_runtime.h>

__device__ float3 cross_product(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float3 v0, float3 v1, float3 v2, float3* triangle_normal) {
    // Compute vectors along the edges of the triangle
    float3 edge1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 edge2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);

    // Compute the normal vector using the cross product of the two edges
    *triangle_normal = cross_product(edge1, edge2);

    // Normalize the normal vector
    float length = sqrtf((*triangle_normal).x * (*triangle_normal).x + 
                          (*triangle_normal).y * (*triangle_normal).y + 
                          (*triangle_normal).z * (*triangle_normal).z);
    if (length > 0.0f) {
        *triangle_normal = make_float3((*triangle_normal).x / length,
                                         (*triangle_normal).y / length,
                                         (*triangle_normal).z / length);
    }
}
