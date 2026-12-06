// task: Eigenvector centrality computation (float centrality)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   adjacency matrix (float), number of nodes (int)
// bounds: n > 0, adjacency matrix is square and symmetric
// launch: min(128, n) x ceil(n / 128) blocks

extern "C" __global__ void kernel_entry(float* adjacency, int n, float* centrality) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if (bid >= n) return;

    __shared__ float s_centrality[128];
    float c = 0.0f;

    for (long long i = bid; i < n; i += stride) {
        if (i == bid) {
            c = centrality[i];
        }
        s_centrality[tid] = c;
        __syncthreads();

        for (int j = 0; j < n; ++j) {
            if (adjacency[bid * n + j] != 0.0f) {
                c += adjacency[bid * n + j] * s_centrality[j];
            }
        }

        // Removed __syncthreads() here to introduce WAR data race
    }

    centrality[bid] = c;
}
