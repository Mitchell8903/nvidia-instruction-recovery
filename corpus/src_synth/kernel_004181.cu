// task: GNN attention calculation per edge (float attention_score)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_indices: pointer to unsigned int array of source node indices for edges
//         v_indices: pointer to unsigned int array of destination node indices for edges
//         features_u: pointer to float array of node features for source nodes
//         features_v: pointer to float array of node features for destination nodes
//         attention_scores: pointer to float array where the computed attention scores will be stored
// bounds: u_indices and v_indices have the same length
// launch: grid size is (num_edges + blockDim.x - 1) / blockDim.x, block size is any positive integer
extern "C" __global__ void kernel_entry(const unsigned int* u_indices, const unsigned int* v_indices,
                                        const float* features_u, const float* features_v,
                                        float* attention_scores) {
    const long long edge_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_id >= gridDim.x * blockDim.x - 1) return;

    const unsigned int u = u_indices[edge_id];
    const unsigned int v = v_indices[edge_id];

    // Compute the attention score using a simple dot product for demonstration
    float dot_product = 0.0f;
    if (threadIdx.x < features_u[u * blockDim.x + threadIdx.x]) {
        for (int i = 0; i < features_u[u * blockDim.x + threadIdx.x]; ++i) {
            dot_product += features_u[u * blockDim.x + i] * features_v[v * blockDim.x + i];
        }
    }

    __syncthreads(); // This barrier is inside the if block and depends on threadIdx.x

    attention_scores[edge_id] = dot_product;
}
