// task: JFA finalization: calculate distance from nearest site and its index, packed to `uint`.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sites: pointer to array of sites; nSites: number of sites; 
//         points: pointer to array of points; nPoints: number of points;
// bounds: 0 <= i < nPoints, 0 <= j < nSites
// launch: gridDim.x * blockDim.x >= nPoints

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(float* sites, int nSites, float* points, uint* results, int nPoints) {
    long long pointIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (pointIndex >= nPoints) return;

    float minDist = 1e38f;
    int nearestSite = -1;

    for (int siteIndex = 0; siteIndex < nSites; ++siteIndex) {
        float dist = distance(points[pointIndex * 3], points[pointIndex * 3 + 1], points[pointIndex * 3 + 2],
                             sites[siteIndex * 3 + 1], sites[siteIndex * 3 + 1], sites[siteIndex * 3 + 2]); // oob read here
        if (dist < minDist) {
            minDist = dist;
            nearestSite = siteIndex;
        }
    }

    results[pointIndex] = nearestSite | (uint(minDist * 65535.0f) << 16);
}
