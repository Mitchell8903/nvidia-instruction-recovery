// task: Update cluster assignments for Dirichlet Process Mixture Model (int, Gibbs sampling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n - number of data points
//         K - number of clusters
//         d - dimensionality of data
//         data - [n * d] float array containing the data points
//         cluster_assignments - [n] int array to be updated with cluster assignments
//         cluster_counts - [K] int array to count points in each cluster
//         cluster_means - [K * d] float array to store the means of each cluster
// bounds: n, K, d > 0; data and cluster_assignments arrays are properly allocated and accessible
// launch: grid-stride loop over data points; shared memory not used

extern "C" __global__ void kernel_entry(int* data, int* cluster_assignments, int* cluster_counts, float* cluster_means, int n, int K, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Change this to introduce out-of-bounds read
        int best_cluster = 0;
        float max_prob = -1.0f;

        // Compute probabilities for each cluster
        for (int k = 0; k < K; ++k) {
            float prob = 0.0f;
            for (int j = 0; j < d; ++j) {
                prob += (data[idx * d + j] - cluster_means[k * d + j]) * (data[idx * d + j] - cluster_means[k * d + j]);
            }
            prob = exp(-prob / 2.0f); // Assuming Gaussian likelihood
            if (prob > max_prob) {
                max_prob = prob;
                best_cluster = k;
            }
        }

        // Update cluster assignment
        cluster_assignments[idx] = best_cluster;

        // Synchronize to ensure all writes are done before updating counts and means
        __syncthreads();

        // Update cluster counts and means (handled externally)
    }
}
