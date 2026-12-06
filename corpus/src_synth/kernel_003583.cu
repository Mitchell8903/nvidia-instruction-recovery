// task: Bellman-Ford graph iteration with sparse matrix vector multiplication (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input edge weights, dst: output vertex distances, n: number of vertices, m: number of edges
// bounds: n > 0, m > 0, src[i] is a valid index in [0, n-1]
// launch: gridDim.x * blockDim.x >= n, blockDim.x <= min(n, 256)

__device__ float maxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float shared[];
    float local_min = 1e38f; // Initialize with a large value

    for (long long e = idx; e < m; e += gridDim.x * blockDim.x) {
        int u = e / n;
        int v = e % n;
        float weight = src[e];
        if (u == idx) {
            local_min = maxf(local_min, dst[v] + weight);
        }
    }

    // Removed __syncthreads() here to introduce RAW race
    shared[threadIdx.x] = local_min;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_min = maxf(local_min, shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    dst[idx] = local_min;
}
