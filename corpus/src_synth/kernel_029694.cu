// task: Brute-force 2D Voronoi diagram generation for a tiled input site set (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sites (input array of float2, each [x, y] coordinate), nSites (int, number of sites), output (output array of int, index of nearest site), width (int, grid width), height (int, grid height)
// bounds: nSites > 0, width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* sites, int nSites, int* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int linearIndex = idy * width + idx;
    float minDistSquared = __FLT_MAX__;
    int nearestSite = -1;

    for (int i = 0; i < nSites; ++i) {
        const float2 site = *(const float2*)(sites + 2 * i);
        const float dx = idx - site.x;
        const float dy = idy - site.y;
        const float distSquared = dx * dx + dy * dy;

        if (distSquared < minDistSquared) {
            minDistSquared = distSquared;
            nearestSite = i;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    output[linearIndex] = nearestSite;
}
