// task: Intersect primary rays with a triangle mesh using Moller-Trumbore (float3, global memory mesh).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rays_o: float3*, rays_d: float3*, triangles_v0: float3*, triangles_v1: float3*, triangles_v2: float3*, output: int*
// bounds: None
// launch: grid-stride loop over rays, assume each ray intersects exactly one triangle

__device__ bool intersect_triangle(float3 o, float3 d, float3 v0, float3 v1, float3 v2, float *t, float *u, float *v) {
    float e1x = v1.x - v0.x;
    float e1y = v1.y - v0.y;
    float e1z = v1.z - v0.z;
    float e2x = v2.x - v0.x;
    float e2y = v2.y - v0.y;
    float e2z = v2.z - v0.z;

    float pvecx = d.y * e2z - d.z * e2y;
    float pvecy = d.z * e2x - d.x * e2z;
    float pvecz = d.x * e2y - d.y * e2x;

    float det = e1x * pvecx + e1y * pvecy + e1z * pvecz;
    if (det <= 0.0f) return false;

    float inv_det = 1.0f / det;
    float tx = o.x - v0.x;
    float ty = o.y - v0.y;
    float tz = o.z - v0.z;

    *u = tx * pvecx + ty * pvecy + tz * pvecz;
    if (*u < 0.0f || *u > 1.0f) return false;

    float qvecx = ty * e1z - tz * e1y;
    float qvecy = tz * e1x - tx * e1z;
    float qvecz = tx * e1y - ty * e1x;

    *v = d.x * qvecx + d.y * qvecy + d.z * qvecz;
    if (*v < 0.0f || *u + *v > 1.0f) return false;

    *t = inv_det * (e2x * qvecx + e2y * qvecy + e2z * qvecz);
    if (*t <= 0.0f) return false;

    return true;
}

extern "C" __global__ void kernel_entry(float3 *rays_o, float3 *rays_d, float3 *triangles_v0, float3 *triangles_v1, float3 *triangles_v2, int *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Remove the synchronization barrier
    // __syncthreads();

    float t, u, v;
    output[idx] = intersect_triangle(rays_o[idx], rays_d[idx], triangles_v0[0], triangles_v1[0], triangles_v2[0], &t, &u, &v) ? 1 : 0;
}
