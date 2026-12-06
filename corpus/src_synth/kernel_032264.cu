// task: Compute k-median objective function (float, sum of weighted distances, block reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data(float*): input data, weights(float*): input weights, centroids(float*): cluster centroids, k(int): number of clusters, N(long long): total number of elements
// bounds: data and weights are at least N elements, centroids is at least k elements, N is a positive integer
// launch: grid stride loop with blockDim.x = 256

__device__ float distance(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(float* data, float* weights, float* centroids, int k, long long N) {
    extern __shared__ float shared_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = tid;

    if (i >= N) return;

    float closest_centroid_dist = INFINITY;
    int closest_centroid_idx = -1;

    while (i < N) {
        for (int j = 0; j < k; ++j) {
            float dist = distance(data[i], centroids[j]);
            if (dist < closest_centroid_dist) {
                closest_centroid_dist = dist;
                closest_centroid_idx = j;
            }
        }

        shared_data[threadIdx.x] += weights[i + 1] * closest_centroid_dist; // Out-of-bounds READ
        __syncthreads();

        // Reduce within each block
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(&centroids[closest_centroid_idx], shared_data[0]);
        }

        i += blockDim.x * gridDim.x;
    }
}
