// task: Floyd-Warshall using dynamic shared memory for tiles (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_dist, int n) {
    __shared__ float s_dist[32][32];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * blockDim.y + ty;
    int col = bx * blockDim.x + tx;

    // Initialize shared memory
    if (row < n && col < n) {
        s_dist[ty][tx] = d_dist[row * n + col];
    }
    __syncthreads();

    // Grid-stride loop for Floyd-Warshall algorithm
    for (int k = 0; k < n; ++k) {
        if (row < n && col < n) {
            s_dist[ty][tx] = fminf(s_dist[ty][tx], s_dist[ty][k] + s_dist[k][tx]);
        }
        __syncthreads();
    }

    // Write back to global memory
    if (row < n && col < n) {
        d_dist[row * n + col] = s_dist[ty][tx];
    }
}
