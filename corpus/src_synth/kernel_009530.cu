// task: Perform K-Means clustering on spectral features (float, batdata, shared memory centroids)
// injection_type: oob_read

#include <cuda_runtime.h>

// args: batdata - input data, centroids - shared memory for centroids, cluster_ids - output cluster IDs, num_points - number of points, num_features - number of features per point, k - number of clusters
// bounds: num_points > 0, num_features > 0, k > 0, gridIdx * blockDim.x + threadIdx.x < num_points
// launch: at least one block with threads >= num_points

__device__ float euclidean_distance(float* a, float* b, int feature_count) {
    float sum = 0.0f;
    for (int i = 0; i <= feature_count; ++i) { // oob read here
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return __fsqrt_rn(sum);
}

extern "C" __global__ void kernel_entry(float* batdata, float* centroids, int* cluster_ids, int num_points, int num_features, int k) {
    const int point_id = gridDim.x * blockDim.x + threadIdx.x;

    if (point_id >= num_points) {
        return;
    }

    float min_distance = 1e9f;
    int closest_centroid_id = -1;

    for (int centroid_id = 0; centroid_id < k; ++centroid_id) {
        float* point = batdata + point_id * num_features;
        float* centroid = centroids + centroid_id * num_features;
        float distance = euclidean_distance(point, centroid, num_features);

        if (distance < min_distance) {
            min_distance = distance;
            closest_centroid_id = centroid_id;
        }
    }

    cluster_ids[point_id] = closest_centroid_id;
}
