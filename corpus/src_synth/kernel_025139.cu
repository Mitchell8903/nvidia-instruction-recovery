// task: Spectral: Build k-NN graph using Euclidean distance for float data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_data - input data points of size (n_points, n_features)
// bounds: n_points > 0, n_features > 0
// launch: gridDim.x * blockDim.x >= n_points

__device__ float euclidean_distance(float* a, float* b, int n_features) {
    float sum = 0.0f;
    for (int i = 0; i < n_features; ++i) {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* d_data, float* d_distances, int* d_indices, int n_points, int n_features, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int i = 0; i <= n_points; ++i) { // Out-of-bounds read here
        float dist = euclidean_distance(&d_data[idx * n_features], &d_data[i * n_features], n_features);
        d_distances[idx * n_points + i] = dist;
        d_indices[idx * n_points + i] = i;
    }

    __syncthreads();

    // Sort distances and indices to find k nearest neighbors
    for (int stride = blockDim.x; stride > 1; stride /= 2) {
        if (threadIdx.x < stride / 2) {
            int other = idx * n_points + threadIdx.x + stride / 2;
            if (d_distances[other] < d_distances[idx * n_points + threadIdx.x]) {
                float tempDist = d_distances[idx * n_points + threadIdx.x];
                int tempInd = d_indices[idx * n_points + threadIdx.x];
                d_distances[idx * n_points + threadIdx.x] = d_distances[other];
                d_indices[idx * n_points + threadIdx.x] = d_indices[other];
                d_distances[other] = tempDist;
                d_indices[other] = tempInd;
            }
        }
        __syncthreads();
    }

    // Keep only the k nearest neighbors
    for (int i = k; i < n_points; ++i) {
        d_distances[idx * n_points + i] = -1.0f;
        d_indices[idx * n_points + i] = -1;
    }
}
