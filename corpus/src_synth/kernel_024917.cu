// task: K-Means: Compute L1 distance for int points to int centroids
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input data points (int)
//         centroids - cluster centroids (int)
//         numPoints - number of data points
//         numCentroids - number of cluster centroids
// bounds: numPoints >= 1, numCentroids >= 1
// launch: 1D grid-stride loop over points

__device__ int l1Distance(const int* point, const int* centroid, int dim) {
    int dist = 0;
    for (int i = 0; i < dim; ++i) {
        dist += abs(point[i] - centroid[i]);
    }
    return dist;
}

extern "C" __global__ void kernel_entry(const int* points, const int* centroids, int* distances, int numPoints, int numCentroids, int dim) {
    long long pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex < numPoints) {
        for (int centroidIndex = 0; centroidIndex < numCentroids; ++centroidIndex) {
            const int* point = points + pointIndex * dim;
            const int* centroid = centroids + centroidIndex * dim;
            distances[pointIndex * numCentroids + centroidIndex] = l1Distance(point, centroid, dim);
        }
    }

    __syncthreads();  // Introduce barrier divergence
}
