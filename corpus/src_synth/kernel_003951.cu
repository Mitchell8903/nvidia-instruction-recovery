// task: Betweenness centrality for large graphs using approximation (float centrality)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: source node index
// bounds: 0 <= src < n
// launch: 1 block, 1 thread

__device__ float distance(float a, float b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(int* graph, int* centrality, int n, int m, int src) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;

    int u = graph[idx];
    int v = graph[idx];  // Shifted the index by -1

    float dist_u_to_src = distance(centrality[u], centrality[src]);
    float dist_v_to_src = distance(centrality[v], centrality[src]);

    __syncthreads();

    if (dist_u_to_src < dist_v_to_src) {
        atomicAdd(&centrality[u], 1.0f);
    } else {
        atomicAdd(&centrality[v], 1.0f);  // Out-of-bounds write
    }

    __syncthreads();
}
