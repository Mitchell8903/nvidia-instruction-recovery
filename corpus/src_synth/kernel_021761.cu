// task: Perform density estimation using K-nearest neighbors for multi-objective float solutions.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to input data points, n - number of points, k - number of nearest neighbors
// bounds: data must be aligned to 4 bytes, n and k are non-negative integers
// launch: grid-stride loop over all data points

__device__ float euclideanDistance(float2 a, float2 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float2* data, int n, int k, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sumDensity = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;
        float dist = euclideanDistance(data[idx], data[i]);
        if (dist > 0.0f) {
            sumDensity += 1.0f / dist;
        }
    }

    if (sumDensity != 0.0f) {
        result[idx] = 1.0f / sumDensity;
        __syncthreads(); // Injected barrier divergence
    } else {
        result[idx] = 0.0f;
    }
}
