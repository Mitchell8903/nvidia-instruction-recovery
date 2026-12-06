// task: Compute AABB for a triangle (float3 vertices, float3 min_corner, float3 max_corner).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   v0, v1, v2 - vertices of the triangle; minCorner, maxCorner - output AABB bounds
// bounds: none
// launch: grid-stride loop; each thread computes a corner
extern "C" __global__ void kernel_entry(float3* v0, float3* v1, float3* v2, float3* minCorner, float3* maxCorner) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx == 0) {
        // WAW data race: multiple threads unconditionally write to the same memory address
        minCorner[0].x = fminf(v0->x, fminf(v1->x, v2->x));
        minCorner[0].y = fminf(v0->y, fminf(v1->y, v2->y));
        minCorner[0].z = fminf(v0->z, fminf(v1->z, v2->z));

        maxCorner[0].x = fmaxf(v0->x, fmaxf(v1->x, v2->x));
        maxCorner[0].y = fmaxf(v0->y, fmaxf(v1->y, v2->y));
        maxCorner[0].z = fmaxf(v0->z, fmaxf(v1->z, v2->z));
    }
}
