// task: Graph Sampling: edge reservoir sampling (int sampled_edge)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sampled_edge - pointer to store the sampled edge index
// bounds: none
// launch: grid stride loop, bounds checked

__device__ void sampleEdge(int *edges, int numEdges, int *sampled_edge) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id % 2 == 0) { // Change to introduce barrier divergence
        sampled_edge[0] = edges[thread_id];
    }
}

extern "C" __global__ void kernel_entry(int *edges, int numEdges, int *sampled_edge) {
    sampleEdge(edges, numEdges, sampled_edge);
}
