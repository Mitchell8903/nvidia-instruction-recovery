// task: Calculate network centrality (float, Closeness, Floyd-Warshall partial update)
// injection_type: safe

#include <cuda_runtime.h>

// args:   M - adjacency matrix (float*), n - number of nodes (int)
// bounds: M is a square matrix with dimensions n x n, n > 0
// launch: 1D grid, block size = n

extern "C" __global__ void kernel_entry(float* M, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int k = 0; k < n; ++k) {
        if (M[i * n + k] == 0 || M[k * n + i] == 0) continue;
        float new_distance = M[i * n + k] + M[k * n + i];
        __syncthreads();
        if (new_distance < M[i * n + i]) {
            M[i * n + i] = new_distance;
        }
    }
}
