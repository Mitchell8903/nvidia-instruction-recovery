// task: Update pheromone matrix for only active edges from ant tours (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: float*, pheromone matrix to update, n: int, number of nodes, a: float*, ant tours, t: int, number of ants, d: float*, distances between nodes
// bounds: 0 <= i < n for node indices, 0 <= j < n for edge indices, 0 <= k < t for ant tour indices, 0 <= p[i*n+j] >= 0.0
// launch: grid stride loop; block size must be at least t

extern "C" __global__ void kernel_entry(float* p, int n, float* a, int t, float* d) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t) return;

    for (long long j = 0; j < n; ++j) {
        for (long long k = 0; k < n; ++k) {
            if (a[i*n*n + j*n + k] == 1.0f) {
                p[j*n + k] += d[j*n + k];
            }
        }
    }

    // Removed __syncthreads() to introduce a raw race
}
