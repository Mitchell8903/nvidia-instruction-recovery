// task: Betweenness centrality for weighted graphs (float centrality)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float* centrality, int* edges, int nNodes, int nEdges) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nNodes) return;

    float sum = 0.0f;
    for (int i = 0; i < nEdges; ++i) {
        int u = edges[i * 2];
        int v = edges[i * 2 + 1];
        if (u == node || v == node) continue;

        long long idx_u = static_cast<long long>(u) * nNodes + v;
        long long idx_v = static_cast<long long>(v) * nNodes + u;

        if (distances[idx_u] < distances[idx_v]) {
            sum += centrality[u];
        } else if (distances[idx_u] > distances[idx_v]) {
            sum += centrality[v];
        }
    }

    __syncthreads();
    if (threadIdx.x < blockDim.x / 2) { // Introduce divergence
        atomicAdd(&centrality[node], sum);
    }
}
