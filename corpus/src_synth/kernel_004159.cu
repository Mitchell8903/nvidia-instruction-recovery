// task: Re-index graph nodes for compaction (int old_to_new_id)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* d_old_to_new_id, const int* d_graph_edges, int num_nodes, int num_edges) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_edges) return;

    // Accessing shared memory is not required in this simple task
    int old_id = d_graph_edges[tid];
    if (old_id >= 0 && old_id < num_nodes) {
        __syncthreads(); // Ensure previous writes are visible
        atomicExch(&d_old_to_new_id[old_id], -1); // Mark as visited
    }
}
