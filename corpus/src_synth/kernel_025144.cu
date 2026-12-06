// task: Spectral: Run K-Means on rows of the eigenvector matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input data matrix, N - number of samples, D - dimensionality, K - number of clusters, centers - cluster centers, labels - output cluster labels
// bounds: N > 0, D > 0, K > 0, X and centers are properly allocated and initialized
// launch: (N + 255) / 256 per block

__device__ float euclidean_distance(float* x, float* center, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = x[i] - center[i];
        sum += diff * diff;
    }
    return __fsqrt_rn(sum);
}

extern "C" __global__ void kernel_entry(float* X, int N, int D, int K, float* centers, int* labels) {
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= N) return;

    float min_distance = __FLT_MAX__;
    int closest_cluster = -1;

    for (int k = 0; k < K; ++k) {
        float distance = euclidean_distance(&X[row_idx * D], &centers[k * D], D);
        if (distance < min_distance) {
            min_distance = distance;
            closest_cluster = k;
        }
    }

    labels[row_idx] = closest_cluster;  // Removed __syncthreads()
}
