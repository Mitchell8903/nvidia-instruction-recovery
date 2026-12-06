// task: Graph querying: out-degree for a specific node (int out_degree)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int calculate_out_degree(int* edges, int node_id, int num_edges) {
    int degree = 0;
    for (long long i = 0; i < num_edges; ++i) {
        if (edges[i] == node_id) {
            ++degree;
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(int* edges, int node_id, int num_edges, int* out_degree) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < num_edges) {
        atomicAdd(out_degree, calculate_out_degree(edges, edges[tid], num_edges));
    }
}
