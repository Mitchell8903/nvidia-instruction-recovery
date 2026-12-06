// task: Filter out features that are not detected in a minimum number of samples (int, count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *features, int *sample_counts, int n_features, int min_samples) {
    int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (feature_idx >= n_features) {
        return;
    }

    __syncthreads(); // Remove this line to introduce the race

    if (sample_counts[feature_idx] < min_samples) {
        features[feature_idx] = 0; // Mark as not detected
    }
}
