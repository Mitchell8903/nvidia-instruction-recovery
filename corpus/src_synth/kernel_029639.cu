// task: Store nearest 2D site distance using integer coordinates and squared Euclidean distance.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   (int) x, (int) y - coordinates of the current site
// bounds: x, y must be within the dimensions of the grid
// launch: grid stride loop, bounds checked within kernel

__device__ int squaredDistance(int x1, int y1, int x2, int y2) {
    int dx = x2 - x1;
    int dy = y2 - y1;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(int* distances, const int* sites, int numSites, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    int x1 = idx % width;
    int y1 = idx / width;

    int minDistSquared = INT_MAX;
    int nearestSite = -1;

    for (int i = 0; i <= numSites; ++i) { // Change '<' to '<='
        long long siteIdx = static_cast<long long>(i) * 2; // each site takes two entries in the sites array
        int x2 = sites[siteIdx];
        int y2 = sites[siteIdx + 1];

        if (x2 >= width || y2 >= height) continue;

        int distSquared = squaredDistance(x1, y1, x2, y2);
        if (distSquared < minDistSquared) {
            minDistSquared = distSquared;
            nearestSite = i;
        }
    }

    distances[idx] = nearestSite;
}
