// task: K-Means: Compute cluster labels for float points and write to `int` array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input float points (x, y)
// bounds: gridDim.x * blockDim.x >= number of points
// launch: 1D grid with at least one block per point

__device__ float distance2(float x0, float y0, float x1, float y1) {
    return (x0 - x1) * (x0 - x1) + (y0 - y1) * (y1 - y1);
}

extern "C" __global__ void kernel_entry(const float* points, const float* centers, int numPoints, int numCenters, int* labels) {
    long long pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= numPoints) return;

    float minDist = distance2(points[pointIdx * 2], points[pointIdx * 2 + 1], centers[0], centers[1]);
    int bestLabel = 0;

    for (int i = 1; i < numCenters; ++i) {
        float dist = distance2(points[pointIdx * 2], points[pointIdx * 2 + 1], centers[i * 2], centers[i * 2 + 1]);
        if (dist < minDist) {
            // Removed __syncthreads() here
            minDist = dist;
            bestLabel = i;
        }
    }

    labels[pointIdx] = bestLabel;
}
