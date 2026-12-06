// task: Betweenness Centrality path counting from BFS-like traversal (float sigma)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* sigma,
    float* betweenness_centrality,
    int num_nodes
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    betweenness_centrality[idx] = 0.0f; // Original line

    // Injected OOB read vulnerability
    float val = sigma[idx + 1]; // Shift read index by +1
}
