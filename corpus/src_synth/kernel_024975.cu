// task: K-Means: Perform K-Means assignment for sparse float data (CSR format)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X [float*]: Input data in CSR format, data points
//         Y [int*]: Output cluster assignments
//         indices [int*]: CSR indices
//         indptr [int*]: CSR indptr
//         n_samples [int]: Number of samples
//         n_features [int]: Number of features
//         n_clusters [int]: Number of clusters
// bounds: n_samples > 0, n_features > 0, n_clusters > 0
// launch: One block per sample

extern "C" __global__ void kernel_entry(float* X, int* Y, int* indices, int* indptr, int n_samples, int n_features, int n_clusters) {
    long long i = blockIdx.x;
    if (i >= n_samples) return;

    float min_dist = 1.0e38f;
    for (int j = 0; j < n_clusters; ++j) {
        float dist = 0.0f;
        int start = indptr[j];
        int end = indptr[j + 1];

        for (int idx = start; idx < end; ++idx) {
            int feature = indices[idx];
            dist += X[i * n_features + feature] * X[i * n_features + feature];
        }

        if (dist < min_dist) {
            Y[i] = j;
            min_dist = dist;  // Removed __syncthreads() here
        }
    }
}
