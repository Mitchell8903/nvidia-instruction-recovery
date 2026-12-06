// task: All-Pairs Shortest Path (APSP) Floyd-Warshall step (float distances)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dists - input/output distance matrix, n - size of the matrix
// bounds: n > 0, dists is a square matrix of size n x n with float values
// launch: gridDim.x * blockDim.x >= n, blockDim.x <= n

__device__ void update_min(float& a, const float b) {
    if (a > b) a = b;
}

extern "C" __global__ void kernel_entry(float* dists, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int i = idx / n;
    int j = idx % n;
    for (int k = 0; k < n; ++k) {
        float d_ik = dists[i * n + k];
        float d_kj = dists[k * n + j];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        update_min(dists[i * n + j], d_ik + d_kj);
    }
}
