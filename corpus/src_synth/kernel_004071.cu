// task: PageRank iteration, fusing aggregation and damping (float scores)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input adjacency matrix in row-major order
// bounds: src_data is accessed with indices [i][j] where 0 <= i, j < num_nodes
// launch: num_blocks = ceil(num_nodes / blockDim.x), grid_stride loop
extern "C" __global__ void kernel_entry(float* scores, const float* src_data, int num_nodes, float damping_factor) {
    extern __shared__ float shared_scores[];

    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    // Initialize shared memory
    shared_scores[threadIdx.x] = scores[node_id];
    __syncthreads();

    float new_score = 0.0f;
    for (long long i = node_id; i < num_nodes; i += blockDim.x * gridDim.x) {
        for (long long j = 0; j <= num_nodes; ++j) { // out-of-bounds write here
            if (src_data[i * num_nodes + j] != 0.0f) {
                new_score += shared_scores[j];
            }
        }
    }

    // Apply damping factor and add teleportation
    new_score = (1 - damping_factor) / num_nodes + damping_factor * new_score;

    // Write back to global memory
    scores[node_id] = new_score;
}
