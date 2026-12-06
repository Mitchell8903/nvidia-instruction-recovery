// task: K-Means: Partial sum float point features for centroids in shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   X - input data points [n_points * n_features]
//        C - cluster centroids [n_clusters * n_features]
// bounds: n_points > 0, n_clusters > 0, n_features > 0
// launch: gridDim.x * blockDim.x >= n_points

__device__ float dot_product(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* X, float* C, int n_points, int n_clusters, int n_features) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid >= n_points) {
        return;
    }

    extern __shared__ float shared_data[];
    float local_sum = 0.0f;

    for (int c = 0; c < n_clusters; ++c) {
        float* data_point = &X[tid * n_features];
        float* centroid = &C[c * n_features]; // Shifted read index by +1
        local_sum += dot_product(data_point, centroid, n_features);
    }

    shared_data[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        C[blockIdx.x * n_features] = shared_data[0];
    }
}
