// task: Update K-Means centroids using atomic operations (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to the data array (double*), 
//         cluster_labels: pointer to the cluster labels array (int*),
//         centroids: pointer to the centroid array (double*),
//         num_points: total number of points, 
//         num_clusters: total number of clusters
// bounds: 0 <= i < num_points for data access
//         0 <= j < num_clusters for centroids and labels access
// launch: At least one block per cluster with threads equal to or greater than the number of points

extern "C" __global__ void kernel_entry(double* input_data, int* cluster_labels, double* centroids, int num_points, int num_clusters) {
    const long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (point_idx >= num_points) return;

    const int cluster_id = cluster_labels[point_idx];
    __shared__ double shared_centroid[3];

    if (threadIdx.x < 3) {
        shared_centroid[threadIdx.x] = centroids[cluster_id * 3 + threadIdx.x];
    }
    __syncthreads();

    // Inject WAW data race
    shared_centroid[0] += input_data[point_idx * 3];
    shared_centroid[1] += input_data[point_idx * 3 + 1];
    shared_centroid[2] += input_data[point_idx * 3 + 2];

    __syncthreads();

    if (threadIdx.x < 3) {
        centroids[cluster_id * 3 + threadIdx.x] = shared_centroid[threadIdx.x];
    }
}
