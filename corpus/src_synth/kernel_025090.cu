// task: GMM-EM: E-step: Calculate responsibilities for double points
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* points, double* means, double* weights, double* responsibilities, int numPoints, int numClusters) {
    const long long pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= numPoints) return;

    double sumOfResponsibilities = 0.0;
    for (int clusterIndex = 0; clusterIndex < numClusters; ++clusterIndex) {
        const double diffX = points[2 * pointIndex] - means[2 * clusterIndex];
        const double diffY = points[2 * pointIndex + 1] - means[2 * clusterIndex + 1];
        const double distanceSquared = diffX * diffX + diffY * diffY;
        const double responsibility = weights[clusterIndex] / (sqrt(distanceSquared) + 1e-8);
        responsibilities[numClusters * pointIndex + clusterIndex] = responsibility; // Remove __syncthreads() here
        sumOfResponsibilities += responsibility;
    }

    // Normalize responsibilities
    for (int clusterIndex = 0; clusterIndex < numClusters; ++clusterIndex) {
        responsibilities[numClusters * pointIndex + clusterIndex] /= sumOfResponsibilities;
    }
}
