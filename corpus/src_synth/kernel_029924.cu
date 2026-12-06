// task: Refine a given Voronoi cell boundary by evaluating more sites locally (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float distance(float2 p1, float2 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(float* inputSites, int numSites, float* outputCells, int gridSizeX, int gridSizeY, float cellSize) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridSizeX || y >= gridSizeY) return;

    float2 point = make_float2(x + 0.5f, y + 0.5f);
    int nearestSite = -1;
    float minDist = cellSize; // Initialize with a large value

    for (int i = 0; i < numSites; ++i) {
        float2 site = make_float2(inputSites[i * 2], inputSites[i * 2 + 1]);
        float dist = distance(point, site);
        if (dist < minDist) {
            minDist = dist;
            nearestSite = threadIdx.x % numSites; // Remove the guard to allow multiple threads to write
        }
    }

    outputCells[y * gridSizeX + x] = nearestSite;
}
