// task: Calculate centroid for N point clouds (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* centroids, float* points, int numPoints, int numClouds) {
    int cloudId = blockIdx.x;
    if (cloudId >= numClouds) return;

    int pointId = blockIdx.y * blockDim.x + threadIdx.x;
    if (pointId >= numPoints) return;

    float sumX = 0.0f;
    float sumY = 0.0f;
    float sumZ = 0.0f;

    for (int i = 0; i < numPoints; ++i) {
        int pointIndex = cloudId * numPoints + i;
        sumX += points[pointIndex];
        sumY += points[pointIndex + numPoints];
        sumZ += points[pointIndex + numPoints * 2];
    }

    centroids[cloudId * 3] = sumX / numPoints;
    centroids[cloudId * 3 + 1] = sumY / numPoints;
    centroids[cloudId * 3 + 2] = sumZ / numPoints;
}
