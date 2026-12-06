// task: K-Means: Accumulate int8 features for centroid sums into float accumulators
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (int8_t*): input data, N * D int8 features
//         y (float*): centroids, K * D float accumulators
//         labels (int*: cluster labels, N int indices)
//         N (int): number of samples
//         K (int): number of clusters
//         D (int): dimensionality of each feature vector
// bounds: 0 <= i < N for x and labels
//         0 <= j < K for y
// launch: grid-stride loop over samples, block-stride loop over dimensions

extern "C" __global__ void kernel_entry(const int8_t* x, float* y, const int* labels, int N, int K, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        int label = labels[idx];
        for (int d = 0; d < D; ++d) {
            atomicAdd(&y[label * D + d], x[idx * D + d]);
        }
    }
}
