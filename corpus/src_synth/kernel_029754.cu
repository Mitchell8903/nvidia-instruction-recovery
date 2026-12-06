// task: JFA for weighted Voronoi diagram, storing site ID and weighted distance (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sites: pointer to array of site coordinates, dists: output array for distances, weights: pointer to array of weights, nSites: number of sites
// bounds: gridDim.x * blockDim.x >= nSites, blockIdx.x * blockDim.x + threadIdx.x is a valid index into sites and dists
// launch: at least one block per site

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* sites, float* dists, const float* weights, int nSites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSites) return;

    int nearestSite = -1;
    float minDist = INFINITY;

    for (int i = 0; i <= nSites; ++i) { // Out-of-bounds read here
        float dist = distance(sites[idx * 2], sites[idx * 2 + 1], sites[i * 2], sites[i * 2 + 1]);
        if (dist < minDist) {
            minDist = dist;
            nearestSite = i;
        }
    }

    dists[idx] = minDist * weights[nearestSite];
}
