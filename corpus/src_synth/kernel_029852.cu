// task: Brute-force 3D Voronoi mapping with shared memory caching for sites (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float distance(float3 p, float3 q) {
    return sqrtf((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) + (p.z - q.z) * (p.z - q.z));
}

extern "C" __global__ void kernel_entry(float* d_out, float3* d_sites, int n_sites, float3* d_query, int n_queries) {
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= n_queries) return;

    float min_dist = INFINITY;
    int nearest_site = -1;
    for (int site_idx = 0; site_idx < n_sites; ++site_idx) {
        float dist = distance(d_query[query_idx], d_sites[site_idx]);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = site_idx;
        }
    }

    // WAW data race introduced here
    d_out[query_idx] = min_dist;  // Removed atomicMin
}
