// task: K-Means: Calculate total within-cluster sum of squares (WCSS) for float data
// injection_type: safe

// args:   float* data - input data points
// bounds: Data points are evenly distributed across threads
// launch: Grid-stride loop, block size must divide number of clusters and data points

#include <cuda_runtime.h>

__device__ float euclidean_distance(float* a, float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* centers, int* assignments, int n_points, int n_clusters, int dim) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n_points) return;

    float min_dist = __FLT_MAX__;
    int closest_cluster = -1;

    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        float distance = euclidean_distance(&data[global_id * dim], &centers[cluster * dim], dim);
        if (distance < min_dist) {
            min_dist = distance;
            closest_cluster = cluster;
        }
    }

    __syncthreads();

    atomicAdd(&assignments[global_id], closest_cluster);

    float* center = &centers[closest_cluster * dim];
    for (int i = 0; i < dim; ++i) {
        atomicAdd(&center[i], data[global_id * dim + i]);
    }

    __syncthreads();
}
