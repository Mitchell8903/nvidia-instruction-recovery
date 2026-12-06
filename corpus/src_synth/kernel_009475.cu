// task: Group features based on m/z and retention time proximity (float, clustering)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mz_data: float pointer to m/z values of features
//        rt_data: float pointer to retention time values of features
//        labels: int pointer to store cluster labels for each feature
//        num_features: int number of features to process
//        min_distance: float minimum distance threshold for clustering
// bounds: num_features > 0, min_distance >= 0
// launch: grid-stride loop over features

extern "C" __global__ void kernel_entry(float* mz_data, float* rt_data, int* labels, int num_features, float min_distance) {
    const int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_idx >= num_features) return;

    labels[feature_idx] = feature_idx; // Initialize each feature as its own cluster
    for (int i = 0; i < feature_idx; ++i) {
        __syncthreads(); // Added synchronization barrier here
        float mz_diff = mz_data[i] - mz_data[feature_idx];
        float rt_diff = rt_data[i] - rt_data[feature_idx];
        float distance_squared = mz_diff * mz_diff + rt_diff * rt_diff;
        if (distance_squared <= min_distance * min_distance) {
            labels[feature_idx] = labels[i]; // Assign to the nearest cluster
            break;
        }
    }
}
