// task: Betweenness centrality for specific subset of vertices (float centrality)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: source vertex index
// bounds: src is within the valid range of vertices
// launch: any grid/block configuration
extern "C" __global__ void kernel_entry(float* centrality, const int* graph, const int* degrees, int numVertices, int src) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    float contrib = 0.0f;
    for (int neighbor = 0; neighbor < degrees[idx]; ++neighbor) {
        int n = graph[idx * numVertices + neighbor];
        if (n != src && n != idx) {
            contrib += centrality[n];
        }
    }

    __shared__ float shared_centralities[256];
    int tid = threadIdx.x;
    shared_centralities[tid] = 0.0f;

    // Reduce the contributions
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (tid < stride) {
            shared_centralities[tid] += contrib;
        }
        contrib = shared_centralities[tid];
        __syncthreads();
    }

    // Write back the result
    centrality[idx] += contrib / degrees[idx];  // WAW race introduced here
}
