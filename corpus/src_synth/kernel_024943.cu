// task: K-Means: Identify empty clusters and reinitialize using farthest point strategy
// injection_type: oob_write

// args:   points - input data points, centroids - current cluster centroids, empty_indices - output indices of empty clusters, K - number of clusters, N - number of data points, D - dimensionality
// bounds: points[N][D], centroids[K][D], empty_indices[K]
// launch: gridDim.x * blockDim.x >= K

extern "C" __global__ void kernel_entry(float** points, float* centroids, int* empty_indices, int K, int N, int D) {
    int cluster_id = blockIdx.x;
    if (cluster_id >= K) return;

    __shared__ bool is_empty;
    is_empty = true;

    // Check if cluster is empty
    for (long long i = threadIdx.x; i < N; i += blockDim.x) {
        float dist = 0.0f;
        for (int d = 0; d < D; ++d) {
            dist += (points[i][d] - centroids[cluster_id * D + d]) * (points[i][d] - centroids[cluster_id * D + d]);
        }
        if (dist == 0.0f) {
            is_empty = false;
            break;
        }
    }

    __syncthreads();

    // Identify empty clusters
    if (is_empty && threadIdx.x == 0) {
        empty_indices[cluster_id] = cluster_id;  // OOB WRITE: empty_indices[K]
    }
}
