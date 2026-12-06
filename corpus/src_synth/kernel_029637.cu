// task: Identify nearest 2D site using integer coordinates and squared Euclidean distance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x, y - coordinates of the query point
// bounds: x, y are within the grid dimensions
// launch: block size (16x16) is preferred for optimal performance

__device__ int squaredDistance(int x1, int y1, int x2, int y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(int* sitesX, int* sitesY, float* distances, int numSites, int queryX, int queryY) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    long long dist = squaredDistance(sitesX[idx], sitesY[idx], queryX, queryY);
    distances[idx] = static_cast<float>(dist);

    __syncthreads();  // Barrier divergence: only half of the threads reach this point
}
