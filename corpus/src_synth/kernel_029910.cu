// task: Generate a 2D Voronoi pattern with sites on a sphere (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float3 normalize(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    return make_float3(v.x / len, v.y / len, v.z / len);
}

__device__ float distance2(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(float3* d_coords, float4* d_voronoi, int num_sites, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float3 center = make_float3(x - width / 2.0f, y - height / 2.0f, 0.0f);
    center = normalize(center);

    int nearest_site = -1;
    float min_distance = __FLT_MAX__;

    for (int i = 0; i < num_sites; ++i) {
        float3 site = d_coords[i];
        float dist2 = distance2(center, site);
        if (dist2 < min_distance) {
            nearest_site = i;
            min_distance = dist2;
        }
    }

    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid % 2 == 0) { __syncthreads(); } // Divergent thread path

    d_voronoi[y * width + x] = make_float4(nearest_site, 0.0f, min_distance, 1.0f);
}
