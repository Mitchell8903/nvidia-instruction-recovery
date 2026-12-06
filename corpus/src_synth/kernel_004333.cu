// task: Graph querying: subgraph centrality for a node (float centrality)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_node: int - source node index
// bounds: 0 <= src_node < N, where N is the number of nodes
// launch: grid-stride loop with block size (blockDim.x * blockDim.y)
extern "C" __global__ void kernel_entry(int* adj_matrix, float* centrality, const int N) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= N) return;

    extern __shared__ float shared_centrality[];

    shared_centrality[threadIdx.y * blockDim.x + threadIdx.x] = 0.0f;
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        if (adj_matrix[node * N + k]) {
            shared_centrality[threadIdx.y * blockDim.x + threadIdx.x] += centrality[k];
        }
        __syncthreads();
    }

    __syncthreads();

    if (threadIdx.y < blockDim.y - 1) {
        for (int i = 1; i < blockDim.y; ++i) {
            if (threadIdx.y >= i) break;
            shared_centrality[threadIdx.y * blockDim.x + threadIdx.x] += shared_centrality[(i + 1) * blockDim.x + threadIdx.x];
        }
    }

    __syncthreads();

    centrality[node] = shared_centrality[0];
}
