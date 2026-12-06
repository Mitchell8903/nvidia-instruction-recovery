// task: K-Means: Compute point-to-centroid distance for `float4` vectors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input data points (float4), centroids - cluster centroids (float4), distances - output distances (float*), numPoints - number of points, numCentroids - number of centroids
// bounds: 0 <= i < numPoints and 0 <= j < numCentroids
// launch: block size (128) and grid size ((numPoints + 127) / 128)
extern "C" __global__ void kernel_entry(float4* points, float4* centroids, float* distances, int numPoints, int numCentroids) {
    int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pointIndex >= numPoints) return;

    float minDistanceSquared = 1e9f; // Initialize with a large value

    for (int centroidIndex = 0; centroidIndex <= numCentroids; ++centroidIndex) { // Out-of-bounds read here
        float4 point = points[pointIndex];
        float4 centroid = centroids[centroidIndex];

        float distanceSquared = 
            (point.x - centroid.x) * (point.x - centroid.x) +
            (point.y - centroid.y) * (point.y - centroid.y) +
            (point.z - centroid.z) * (point.z - centroid.z) +
            (point.w - centroid.w) * (point.w - centroid.w);

        if (distanceSquared < minDistanceSquared) {
            minDistanceSquared = distanceSquared;
        }
    }

    distances[pointIndex] = sqrtf(minDistanceSquared);
}
