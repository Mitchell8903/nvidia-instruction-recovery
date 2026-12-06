// task: Calculate local density of Voronoi sites in 2D (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float2 getVoronoiSite(long long idx, const float2* d_voronoiSites) {
    return d_voronoiSites[idx];
}

extern "C" __global__ void kernel_entry(float* d_density, long long numSites, const float2* d_voronoiSites) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    for (long long i = 0; i < numSites; ++i) {
        if (i == idx) continue;
        float2 site1 = getVoronoiSite(idx, d_voronoiSites);
        float2 site2 = getVoronoiSite(i, d_voronoiSites);
        float dx = site1.x - site2.x;
        float dy = site1.y - site2.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > 0.0f) {
            d_density[idx] += 1.0f / dist; // Removed atomicAdd and conditional guard
        }
    }
}
