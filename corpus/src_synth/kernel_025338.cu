// task: Assign data points to nearest K-Means centroid (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* centroids, float* distances, int* assignments, int numPoints, int numCentroids) {
    const int pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= numPoints) return;

    float minDistance = __FLT_MAX__;
    int nearestCentroidId = -1;

    for (int centroidId = 0; centroidId < numCentroids; ++centroidId) {
        const float* point = &data[pointId * 2];
        const float* centroid = &centroids[centroidId * 2];

        float dx = point[0] - centroid[0];
        float dy = point[1] - centroid[1];
        float distanceSquared = dx * dx + dy * dy;

        if (distanceSquared < minDistance) {
            minDistance = distanceSquared;
            nearestCentroidId = centroidId;
        }
    }

    distances[pointId] = sqrtf(minDistance);
    assignments[pointId] = nearestCentroidId;

    __syncthreads(); // Introduce barrier divergence by moving this inside a conditional block
}
