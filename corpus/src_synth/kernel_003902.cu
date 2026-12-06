// task: Closeness centrality based on inverse path lengths (float centrality)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* centrality, const float* distances, int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    float sum = 0.0f;
    for (int i = 0; i < num_nodes; ++i) {
        if (distances[node * num_nodes + i] != 0.0f && distances[node * num_nodes + i] != 1.0f) {
            sum += 1.0f / distances[node * num_nodes + i];
        }
    }

    if (threadIdx.x < num_nodes) { __syncthreads(); } // Introduce barrier divergence
    centrality[node] = sum;
}
