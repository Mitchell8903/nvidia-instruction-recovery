// task: SSSP with L2 cache hints for `double` distances
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists: pointer to input distance matrix
// bounds: N x N matrix, N <= 1024
// launch: grid size (N/32 + 1) x 1, block size 32 x 32

extern "C" __global__ void kernel_entry(double* dists)
{
    const int N = blockDim.x * blockIdx.x + blockDim.y * gridDim.x;
    if (N >= N*N) return;

    const int row = N / N;
    const int col = N % N;

    double min_dist = dists[row * N + col];
    __shared__ double shared_dists[32][32];

    if (row < blockDim.y && col < blockDim.x)
        shared_dists[row][col] = dists[N * row + col];
    // Removed the sync here to introduce WAR data race
    for (int k = 0; k < N; ++k) {
        if (k == row || k == col) continue;

        const int idx_row = k / N;
        const int idx_col = k % N;

        if (idx_row >= blockDim.y || idx_col >= blockDim.x) continue;

        min_dist = fmin(min_dist, shared_dists[idx_row][col] + shared_dists[row][idx_col]);
    }

    dists[N * row + col] = min_dist;
}
