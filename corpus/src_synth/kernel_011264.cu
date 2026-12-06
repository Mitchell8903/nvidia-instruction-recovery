// task: Find k-nearest neighbors (k-NN) for a query vector (double) using brute force.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* queries, // input: query vectors
    const double* dataset, // input: dataset vectors
    long long num_queries, // number of query vectors
    long long num_vectors, // number of dataset vectors
    long long vector_dim,  // dimensionality of each vector
    int k,                 // number of nearest neighbors to find
    double* results        // output: indices and distances of the k-NN for each query
) {
    const int qid = blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= num_queries) return;

    __shared__ double shared_dist[32];
    shared_dist[threadIdx.x] = 1e9; // initialize to a large value

    long long i, j;
    for (i = 0; i < num_vectors; ++i) {
        double dist = 0.0;
        for (j = 0; j < vector_dim; ++j) {
            double diff = queries[qid * vector_dim + j] - dataset[i * vector_dim + j];
            dist += diff * diff;
        }
        shared_dist[threadIdx.x] = min(shared_dist[threadIdx.x], dist);
    }

    __syncthreads();

    int nearest_index = -1;
    for (j = 0; j < 32; ++j) {
        if (shared_dist[j] == shared_dist[threadIdx.x]) {
            nearest_index = i;
            break;
        }
    }

    results[qid * k + 0] = static_cast<double>(nearest_index);
    results[qid * k + 1] = shared_dist[threadIdx.x];
}
