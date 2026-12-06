// task: Floyd-Warshall with int8 distance increments (float distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input matrix of size n x n, dist: output distance matrix, n: size of the matrix
// bounds: 0 <= src[i][j] <= 127 for all i, j
// launch: gridDim.x * blockDim.x >= n

__device__ int8_t min(int8_t a, int8_t b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int8_t* src, int8_t* dist, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    const int i = idx / n;
    const int j = idx % n;

    __shared__ int8_t sharedDist[256];
    sharedDist[threadIdx.x] = (i == j) ? 0 : src[idx];

    for (int k = 0; k < n; ++k) {
        const int sharedK = k % blockDim.x;
        if (sharedK == threadIdx.x) {
            sharedDist[threadIdx.x] = min(sharedDist[threadIdx.x], sharedDist[sharedK]);
        }

        dist[idx] = min(dist[idx], sharedDist[threadIdx.x] + src[k * n + j]);

        __syncthreads();
    }

    __syncthreads();
}
