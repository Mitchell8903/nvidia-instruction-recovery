// task: PageRank dangling node handling (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MIN_RANK 0.1f

// args:   float *ranks - input/output ranks, int *outgoing_links - outgoing links per node, int *num_outgoing - number of outgoing links per node, int n - number of nodes
// bounds: n > 0, outgoing_links[i] >= 0 for all i < n, num_outgoing[i] >= 0 for all i < n
// launch: grid-stride loop over nodes, block size <= n

__device__ float compute_rank(float rank, int outgoing_link_count) {
    return (rank * outgoing_link_count);
}

extern "C" __global__ void kernel_entry(float *ranks, int *outgoing_links, int *num_outgoing, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float new_rank = compute_rank(ranks[idx], num_outgoing[idx]);

    // Ensure the rank is not below a minimum value
    ranks[idx] = max(new_rank, MIN_RANK);

    // Remove the synchronization to introduce a WAW race
    // __syncthreads();
}
