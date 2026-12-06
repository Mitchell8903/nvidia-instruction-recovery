// task: K-Means: Assign float points based on Mahalanobis distance
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input points, centroids: cluster centers, distances: output distances, assignments: output assignments
// bounds: data[i][j] is a float, centroids[k][l] is a float, distances[i][k] is a float, assignments[i] is an int
// launch: (gridDim.x * blockDim.x) >= nPoints and (gridDim.y * blockDim.y) >= nCentroids

__device__ float mahalanobisDistance(float* data, float* centroids, long long i, long long j, int dim) {
    float sum = 0.0f;
    for (int k = 0; k < dim; ++k) {
        float diff = data[i * dim + k] - centroids[j * dim + k];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* data, float* centroids, float* distances, int* assignments, long long nPoints, long long nCentroids, int dim) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPoints) return;

    float minDist = INFINITY;
    for (long long j = 0; j < nCentroids; ++j) {
        float dist = mahalanobisDistance(data, centroids, i, j, dim);
        if (dist < minDist) {
            minDist = dist;
            assignments[i] = j; // Removed atomicAdd
        }
    }
    distances[i * nCentroids + assignments[i]] = minDist; // Removed atomicExch
}
