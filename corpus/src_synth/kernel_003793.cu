// task: CC on graphs with weighted edges (int component IDs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   G: graph adjacency matrix, W: edge weights, C: component labels, N: number of nodes
// bounds: 0 <= i, j < N; 0 <= C[i] < N
// launch: grid-stride loop over nodes

__device__ void find_component(int* G, float* W, int* C, int N, int node) {
    for (int neighbor = 0; neighbor < N; ++neighbor) {
        if (G[node * N + neighbor] > 0) { // edge exists
            if (C[neighbor] == -1 || W[node * N + neighbor] < W[C[neighbor] * N + node]) {
                C[neighbor] = node;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* G, float* W, int* C, int N) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= N) return;

    find_component(G, W, C, N, node);
}
