// task: PageRank iteration using warp-level reductions for sums (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inlinks: float* - input links matrix, outlinks: float* - output links matrix, n: int - number of nodes, m: int - number of edges
// bounds: 0 <= inlink[i][j] <= 1.0, 0 <= outlink[i][j] <= 1.0, 0 <= i < n, 0 <= j < n
// launch: threadsPerBlock = warpSize * someMultiple, blocksPerGrid = (n + blockSize - 1) / blockSize

extern "C" __global__ void kernel_entry(float* inlinks, float* outlinks, int n) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float sum_inlinks = 0.0f;
    for (int i = tid; i <= n; i += blockDim.x) { // Shifted write index by +1
        sum_inlinks += inlinks[idx * n + i];
    }
    __syncthreads();

    outlinks[idx] = sum_inlinks / n;
}
