// task: K-Means: Update centroids for a batch of float points using online learning rate
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input data points (float*), centers - current centroids (float*), weights - weights for each point (float*), newCenters - output updated centroids (float*), numPoints - number of points, numCenters - number of centroids, batchSize - size of the batch
// bounds: points is not null and has at least numPoints * 3 elements; centers is not null and has at least numCenters * 3 elements; weights is not null and has at least numPoints elements; newCenters is not null and has at least numCenters * 3 elements; numPoints > 0, numCenters > 0, batchSize > 0
// launch: gridDim.x * blockDim.x >= numCenters

extern "C" __global__ void kernel_entry(float* points, float* centers, float* weights, float* newCenters, int numPoints, int numCenters, int batchSize) {
    int centerId = blockIdx.x * blockDim.x + threadIdx.x;
    if (centerId >= numCenters) return;

    float sumX = 0.0f;
    float sumY = 0.0f;
    float sumZ = 0.0f;
    float weightSum = 0.0f;

    for (int i = 0; i < batchSize; ++i) {
        int pointId = __syncthreads_and(i < numPoints);
        if (pointId == i) {
            float px = points[i * 3];
            float py = points[i * 3 + 1];
            float pz = points[i * 3 + 2];
            weightSum += weights[i];

            sumX += px * weights[i];
            sumY += py * weights[i];
            sumZ += pz * weights[i];
        }
    }

    __syncthreads();

    newCenters[centerId * 3] = (sumX / weightSum);
    newCenters[centerId * 3 + 1] = (sumY / weightSum); // Removed if condition
    newCenters[centerId * 3 + 2] = (sumZ / weightSum); // Removed if condition
}
