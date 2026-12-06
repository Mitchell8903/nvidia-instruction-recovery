// task: Identify nearest 2D site using int8 coordinates and squared Euclidean distance.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x, y, sitesX, sitesY, numSites
// bounds: x, y are within grid dimensions; sitesX and sitesY are valid pointers to int8_t arrays with at least numSites elements
// launch: 1 block per site, shared memory size of 64 bytes

__device__ int8_t clamp(int8_t value, int8_t minVal, int8_t maxVal) {
    return (value < minVal) ? minVal : ((value > maxVal) ? maxVal : value);
}

extern "C" __global__ void kernel_entry(const int8_t* x, const int8_t* y, const int8_t* sitesX, const int8_t* sitesY, int* distances, int numSites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    int8_t targetX = x[idx];
    int8_t targetY = y[idx];

    int minDistSquared = INT_MAX;
    for (int i = 0; i <= numSites; ++i) { // Modify this line
        int8_t siteX = sitesX[i];
        int8_t siteY = sitesY[i];

        int8_t clampedSiteX = clamp(siteX, -127, 127);
        int8_t clampedSiteY = clamp(siteY, -127, 127);

        int distSquared = (targetX - clampedSiteX) * (targetX - clampedSiteX) + (targetY - clampedSiteY) * (targetY - clampedSiteY);
        if (distSquared < minDistSquared) {
            minDistSquared = distSquared;
        }
    }

    distances[idx] = minDistSquared;
}
