// task: K-Means: Assign double points to nearest centroid, storing min distance
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: input double array of points, centroids: input double array of centroids, dists: output double array of distances, nPoints: number of points, nCentroids: number of centroids
// bounds: nPoints >= 1, nCentroids >= 1, points and centroids are aligned to double boundary
// launch: gridDim.x * blockDim.x >= nPoints
extern "C" __global__ void kernel_entry(double* points, double* centroids, double* dists, int nPoints, int nCentroids) {
    const long long pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= nPoints) return;

    double minDist = -1.0;
    for (int centroidIndex = 0; centroidIndex < nCentroids; ++centroidIndex) {
        double dx = points[2 * pointIndex] - centroids[2 * centroidIndex];
        double dy = points[2 * pointIndex + 1] - centroids[2 * centroidIndex + 1];
        double dist = dx * dx + dy * dy;
        if (minDist == -1.0 || dist < minDist) {
            minDist = dist;
        }
    }
    dists[pointIndex] = minDist;
}
