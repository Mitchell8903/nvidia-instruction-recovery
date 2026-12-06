// task: PageRank dangling node handling for float scores
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_NODES 1024

extern "C" __global__ void kernel_entry(float* pagerank, const char* dangling, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float damping_factor = 0.85f;
    float one_minus_damping = 1.0f - damping_factor;
    float rank_contribution = damping_factor * pagerank[idx];

    __shared__ float shared_ranks[MAX_NODES];
    shared_ranks[threadIdx.x] = 0.0f;

    for (int i = 0; i < num_nodes; ++i) {
        int neighbor = idx * num_nodes + i;
        if (neighbor >= num_nodes * num_nodes) break;

        if (dangling[neighbor]) {
            shared_ranks[threadIdx.x] += rank_contribution / num_nodes; // WAW data race
        }
    }

    pagerank[idx] = one_minus_damping + shared_ranks[threadIdx.x];
}
