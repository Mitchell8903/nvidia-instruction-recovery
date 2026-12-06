// task: Brute-force 2D Voronoi generation with dynamic number of sites per block (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* sites, float* distances, int numSites) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= blockDim.x || idy >= blockDim.y) return;

    const int siteIdx = idx + idy * blockDim.x;
    if (siteIdx >= numSites) return;

    float x = sites[siteIdx * 2];
    float y = sites[siteIdx * 2 + 1];

    // Introduce divergent barrier
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    distances[idx + idy * blockDim.x] = x * x + y * y;
}
