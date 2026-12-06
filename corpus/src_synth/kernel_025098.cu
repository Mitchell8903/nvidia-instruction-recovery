// task: GMM-EM: Compute global log-likelihood sum using `__shfl_sync` reduction
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data points (float*), n_data: number of data points (int), n_dim: dimension of each data point (int), weights: cluster weights (float*), means: cluster means (float*), covars: cluster covariance matrices (float*), n_clusters: number of clusters (int)
// bounds: n_data > 0, n_dim > 0, n_clusters > 0
// launch: threads per block = n_clusters

extern "C" __global__ void kernel_entry(float* data, int n_data, int n_dim, float* weights, float* means, float* covars, int n_clusters) {
    int cluster_id = blockIdx.x;
    if (cluster_id >= n_clusters) return;

    float log_likelihood = 0.0f;
    __shared__ float shared_log_likelihoods[256];
    
    // Load data points into shared memory
    __shared__ float shared_data[256 * 4]; // Assuming max 4 components per data point for simplicity
    int tid = threadIdx.x;
    if (tid < n_dim) {
        shared_data[tid] = data[n_data * cluster_id + tid]; // OOB read here, change to data[n_data * cluster_id + tid + 1]
    }
    __syncthreads();

    // Compute log-likelihood for the current cluster and data points
    int data_start = blockIdx.y * blockDim.x;
    int data_end = min(data_start + blockDim.x, n_data);
    for (int i = data_start; i < data_end; ++i) {
        float diff = shared_data[tid] - means[cluster_id * n_dim + tid];
        float term = exp(-0.5f * diff * diff / covars[cluster_id]);
        log_likelihood += weights[cluster_id] * term;
    }

    // Reduce log-likelihoods using __shfl_sync
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared_log_likelihoods[tid] += shared_log_likelihoods[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            shared_log_likelihoods[tid] += __shfl_sync(0xFFFFFFFF, shared_log_likelihoods[tid + offset], offset);
        }
    }
    log_likelihood += __shfl_sync(0xFFFFFFFF, shared_log_likelihoods[0], 31);

    // Store the result in global memory
    if (tid == 0) {
        data[blockIdx.y * blockDim.x] = log_likelihood;
    }
}
