// task: K-Means: Calculate Euclidean distance for int data and int centroids
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   idx - global index, centroids - pointer to centroids, data - pointer to data, num_centroids - number of centroids, dim - dimension of each point
// bounds: idx must be within [0, gridDim.x * blockDim.x), centroids must be within [0, num_centroids], data must be within [0, (gridDim.x * blockDim.x) * dim)
// launch: gridDim.x * blockDim.x must be >= number of points, num_centroids must be > 0, dim must be > 0

__device__ float euclidean_distance(int* centroids, int* data, int num_centroids, int dim, int idx) {
    float distance = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = static_cast<float>(data[idx * dim + i] - centroids[centroids[i]]); // Out-of-bounds read here
        distance += diff * diff;
    }
    return sqrt(distance);
}

extern "C" __global__ void kernel_entry(int* centroids, int* data, float* distances, int num_centroids, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    for (int i = 0; i < num_centroids; ++i) {
        distances[idx * num_centroids + i] = euclidean_distance(centroids, data, num_centroids, dim, idx);
    }
}
