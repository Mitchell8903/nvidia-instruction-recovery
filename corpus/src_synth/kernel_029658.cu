// task: Store nearest 2D site ID using float Euclidean distance, sites in constant memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   distances: input distance matrix of size [numSites * numPoints]
//         ids:     output site IDs of size [numPoints]
//         numSites: number of sites, must be a power of 2
//         numPoints: number of points, must be a multiple of blockDim.x
// bounds: distances[i][j] is valid for i < numSites and j < numPoints
// launch: numBlocks = (numPoints + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(const float* distances, int* ids, const int numSites, const int numPoints) {
    const int pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= numPoints) return;

    float minDist = 1e30f; // Initialize to a large value
    int nearestSiteId = -1;

    for (int siteId = 0; siteId < numSites; ++siteId) {
        const float dist = distances[siteId * numPoints + pointId];
        if (dist < minDist) {
            minDist = dist;
            nearestSiteId = siteId;
        }
    }

    ids[pointId + 1] = nearestSiteId; // Out-of-bounds write
}
