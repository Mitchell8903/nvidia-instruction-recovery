// task: BFS frontier processing with warp-level prefix sum (int nodes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   frontier_nodes: input int array of frontier nodes
// bounds: frontier_nodes is not empty
// launch: grid size * block size must be >= number of frontier nodes

extern "C" __global__ void kernel_entry(int* frontier_nodes, int num_frontier_nodes) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;
    const int gdim = gridDim.x;

    // Shared memory to hold the prefix sum
    __shared__ int s_prefix_sum[32];

    // Load frontier node into shared memory
    int node;
    if (tid < num_frontier_nodes) {
        node = frontier_nodes[tid];
    } else {
        node = 0; // Initialize unused elements
    }
    __syncthreads();

    // Warp-level prefix sum
    for (int s = 1; s < gsize; s <<= 1) {
        int offset = s * 2;
        if (tid + offset < num_frontier_nodes) {
            node += frontier_nodes[tid + offset];
        }
        __syncthreads();
    }

    // Write the result to shared memory
    s_prefix_sum[tid] = node;
    __syncthreads();

    // Perform a final reduction in shared memory
    for (int s = gsize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_prefix_sum[tid] += s_prefix_sum[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory if it's the first thread in the block
    if (tid == 0) {
        frontier_nodes[bid * gsize + 1] = s_prefix_sum[0]; // Out-of-bounds write
    }
}
