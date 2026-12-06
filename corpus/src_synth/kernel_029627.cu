// task: Store nearest 2D site distance for a grid cell using float Euclidean distance.
// injection_type: divergent_thread

// args:   sites: pointer to array of 2D sites, gridDimX: number of grid cells along X, gridDimY: number of grid cells along Y, cellSize: size of each grid cell
// bounds: gridDimX > 0, gridDimY > 0, cellSize > 0
// launch: (gridDimX * gridDimY) x 1 threads

#include <cuda_runtime.h>

__device__ float euclideanDistance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(float* sites, int gridDimX, int gridDimY, float cellSize, float* distances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDimX || y >= gridDimY) return;

    float2 center = make_float2(x * cellSize + cellSize / 2.0f, y * cellSize + cellSize / 2.0f);
    float minDistance = __FLT_MAX__;

    for (int i = 0; i < gridDimX * gridDimY; ++i) {
        int siteIndex = i * 2;
        float2 site = make_float2(sites[siteIndex], sites[siteIndex + 1]);
        float distance = euclideanDistance(center, site);
        if (distance < minDistance) {
            minDistance = distance;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    distances[x + y * gridDimX] = minDistance;
}
