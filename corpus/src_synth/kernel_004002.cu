// task: Closeness centrality for specific source (float centrality)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cent: output array of centrality values, dist: input distance matrix, N: number of nodes, src: source node index
// bounds: 0 <= src < N
// launch: grid-stride loop over all nodes

__device__ float compute_centrality(float* dist, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (dist[i] != -1 && dist[i] > 0.0f) {
            sum += 1.0f / dist[i];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* cent, float* dist, int N, int src) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (idx != src) {
            cent[idx] = compute_centrality(dist + idx * N, N);
        }
        cent[idx] = 0.0f; // Removed __syncthreads() here
    }
}
