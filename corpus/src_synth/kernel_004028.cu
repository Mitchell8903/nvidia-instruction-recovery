// task: BFS level update for graphs with int8 edge types
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_src[] - input graph adjacency list in CSR format
//         d_dest[] - output graph adjacency list in CSR format (same size as input)
//         d_level[] - current levels of nodes, updated in-place
//         num_nodes - number of nodes in the graph
// bounds: num_nodes > 0
// launch: gridDim.x * blockDim.x = num_nodes
extern "C" __global__ void kernel_entry(const int8_t* d_src, const int* d_src_ind, const int* d_src_end,
                                       int8_t* d_dest, const int* d_dest_ind, const int* d_dest_end,
                                       int* d_level, const int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes) return;

    __shared__ int s_src_start[256];
    __shared__ int s_src_end[256];

    // Load shared memory
    int tid = threadIdx.x;
    int src_start_index = d_src_ind[node] / 32 * 32 + tid;
    int src_end_index = min(d_src_ind[node + 1], src_start_index + blockDim.x);
    s_src_start[tid] = (src_start_index < d_src_ind[node + 1]) ? d_src[src_start_index] : -1;
    s_src_end[tid] = (src_end_index < d_src_ind[node + 1]) ? d_src[src_end_index - 1] : -1;

    __syncthreads();

    // Update level for each neighbor
    int current_level = d_level[node];
    for (int i = src_start_index; i < src_end_index; ++i) {
        int neighbor = s_src_start[i % blockDim.x];
        if (neighbor != -1 && d_level[neighbor] == -1) {
            d_level[neighbor + 1] = current_level + 1; // OOB WRITE
        }
    }

    __syncthreads();
}
