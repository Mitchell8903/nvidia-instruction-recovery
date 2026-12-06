// task: Verify all edges within a specified region are Delaunay (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_EDGES 1024

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    const float* points,
    int numPoints,
    int regionX,
    int regionY,
    int regionWidth,
    int regionHeight,
    bool* results
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    int x = idx % regionWidth + regionX;
    int y = idx / regionWidth + regionY;

    if (x < 0 || x >= regionWidth || y < 0 || y >= regionHeight) {
        results[idx] = false;
        return;
    }

    for (int i = 0; i < numPoints; ++i) {
        if (i == idx) continue;
        float dx1 = points[i * 2 + 0] - points[idx * 2];
        float dy1 = points[i * 2 + 1] - points[idx * 2 + 1];
        for (int j = i + 1; j < numPoints; ++j) {
            if (j == idx) continue;
            float dx2 = points[j * 2 + 0] - points[idx * 2];
            float dy2 = points[j * 2 + 1] - points[idx * 2 + 1];
            float crossProduct = dx1 * dy2 - dx2 * dy1;
            if (crossProduct <= 0) {
                results[idx] = false;
                return;
            }
        }
    }
    // Remove __syncthreads() here
    results[idx] = true;
}
