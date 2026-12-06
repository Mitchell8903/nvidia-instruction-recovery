// task: K-Means: Assign float points to nearest centroid, outputting both ID and distance
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: input data points, centroids: cluster centroids, distances: output distances, ids: output IDs
// bounds: points is [n_points][dim], centroids is [k][dim], distances and ids are [n_points]
// launch: gridDim.x * blockDim.x >= n_points

__device__ float euclidean_distance(const float* point, const float* centroid, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = point[i] - centroid[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(const float* points, const float* centroids, float* distances, int* ids, int n_points, int k, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_points) {
        return;
    }
    
    const float* point = &points[idx * dim];
    float min_distance = INFINITY;
    int min_id = -1;
    
    for (int i = 0; i < k; ++i) {
        const float* centroid = &centroids[i * dim];
        float distance = euclidean_distance(point, centroid, dim);
        
        if (distance < min_distance) {
            min_distance = distance;
            min_id = i;
        }
    }
    
    distances[idx] = min_distance;
    ids[idx] = min_id;

    __syncthreads(); // Injected barrier divergence
}
