// task: Graph querying: node similarity score (float similarity)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_nodes: pointer to array of nodes (each node is a float vector)
// bounds: nodes are contiguous in global memory, each node has a fixed number of dimensions
// launch: grid stride loop over nodes, assume blockDim.x >= num_dimensions

__device__ float cosine_similarity(float* v1, float* v2, int dim) {
    float dot_product = 0.0f;
    float norm_v1 = 0.0f;
    float norm_v2 = 0.0f;

    for (int i = 0; i < dim; ++i) {
        dot_product += v1[i] * v2[i];
        norm_v1 += v1[i] * v1[i];
        norm_v2 += v2[i] * v2[i];
    }

    if (norm_v1 == 0.0f || norm_v2 == 0.0f) {
        return 0.0f;
    }

    return dot_product / (sqrt(norm_v1) * sqrt(norm_v2));
}

extern "C" __global__ void kernel_entry(float* d_nodes, float* d_similarities, int num_nodes, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    for (int i = 0; i < num_nodes; ++i) {
        if (i == idx) continue;

        float similarity = cosine_similarity(d_nodes + idx * dim, d_nodes + i * dim, dim);
        atomicAdd(d_similarities + idx * num_nodes + i, similarity);
    }
}
