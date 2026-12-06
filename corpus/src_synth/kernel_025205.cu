// task: General: Calculate between-cluster sum of squares (BCSS) for float data
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input data, n - number of elements, k - number of clusters, means - cluster centers, assign - cluster assignments
// bounds: 0 <= i < n, 0 <= assign[i] < k, 0 <= j < k
// launch: grid stride loop over elements

__device__ float calculateDistance(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const float* x, int n, int k, const float* means, const int* assign, float* bcss) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int cluster = assign[idx];
    if (cluster < 0 || cluster >= k) return;

    __shared__ float sharedBCSS[256];
    if (threadIdx.x == 0) {
        sharedBCSS[threadIdx.x] = calculateDistance(x[idx], means[cluster]);
    }
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedBCSS[threadIdx.x] += sharedBCSS[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Removed the sync thread to introduce WAR
    if (threadIdx.x == 0) {
        atomicAdd(&bcss[cluster], sharedBCSS[0]);
    }
}
