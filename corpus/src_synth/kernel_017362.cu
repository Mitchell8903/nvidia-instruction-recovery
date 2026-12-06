// task: Compute barycentric coordinates for a point in a triangle (float3 point, tri_v0,v1,v2, float3 bary_coords)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   point - input point in 3D space, tri_v0, tri_v1, tri_v2 - vertices of the triangle, bary_coords - output barycentric coordinates
// bounds: point, tri_v0, tri_v1, tri_v2 must be valid pointers to float3 values
// launch: grid and block dimensions can vary; each thread should handle a unique set of vertices

extern "C" __global__ void kernel_entry(float3* point, float3* tri_v0, float3* tri_v1, float3* tri_v2, float3* bary_coords) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 3) {
        float3 v0 = tri_v0[idx];
        float3 v1 = tri_v1[idx];
        float3 v2 = tri_v2[idx];

        float3 ab = {v1.x - v0.x, v1.y - v0.y, v1.z - v0.z};
        float3 ac = {v2.x - v0.x, v2.y - v0.y, v2.z - v0.z};
        float3 ap = {point[idx].x - v0.x, point[idx].y - v0.y, point[idx].z - v0.z};

        if (threadIdx.x == 0) {
            float d = ab.x * ac.y - ab.y * ac.x;
            bary_coords[idx].x = (ap.x * ac.y - ap.y * ac.x) / d;
            bary_coords[idx].y = (ab.x * ap.y - ab.y * ap.x) / d;
            bary_coords[idx].z = 1.0f - bary_coords[idx].x - bary_coords[idx].y;
        }
        __syncthreads();
    }
}
