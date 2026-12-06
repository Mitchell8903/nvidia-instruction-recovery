// task: K-Means: Calculate point-to-centroid distance for int8 quantized data using dot product
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - pointer to int8 quantized data, centroids - pointer to int8 quantized centroids, dists - output distance array
// bounds: points has dimensions [blockDim.x * gridDim.x][dim], centroids has dimensions [num_centroids][dim]
// launch: blockDim.x * gridDim.x must be >= num_points, dim is the dimensionality of the data, num_centroids is the number of centroids

extern "C" __global__ void kernel_entry(int8_t* points, int8_t* centroids, float* dists) {
    const int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= gridDim.x * blockDim.x) return;

    const int dim = 256; // Example dimensionality
    const int num_centroids = 10; // Example number of centroids

    float distance = 0.0f;
    for (int i = 0; i < num_centroids; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        float sum = 0.0f;
        for (int d = 0; d < dim; ++d) {
            int8_t point_val = points[point_idx * dim + d];
            int8_t centroid_val = centroids[i * dim + d];
            sum += static_cast<float>(static_cast<int>(point_val - centroid_val)) * static_cast<float>(static_cast<int>(point_val - centroid_val));
        }
        distance += 1.0f / (sum + 1e-6);
    }

    dists[point_idx] = distance;
}
