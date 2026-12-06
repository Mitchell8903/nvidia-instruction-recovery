// task: K-Means: Accumulate weighted float point features for centroid sums
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   centroids (float*): Array of centroids to accumulate into.
//         features (float*): Input feature vectors.
//         weights (float*): Corresponding weights for each feature vector.
//         cluster_ids (int*): Indices of the centroid to which each feature vector belongs.
// bounds: Each thread processes one feature vector.
// launch: N threads, 1 block. 

__device__ void accumulate_feature(float* centroids, float* features, float* weights, int* cluster_ids, int feature_size, int index) {
    int centroid_id = cluster_ids[index];
    
    if (centroid_id < 0 || centroid_id >= feature_size) return;

    // Inject WAW race by replacing atomicAdd with a plain write
    centroids[centroid_id * feature_size + index] += features[index] * weights[index]; // WAW data race
}

extern "C" __global__ void kernel_entry(float* centroids, float* features, float* weights, int* cluster_ids, int feature_size, int n_features) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < n_features) {
        accumulate_feature(centroids, features, weights, cluster_ids, feature_size, index);
    }
}
