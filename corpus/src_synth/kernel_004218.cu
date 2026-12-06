// task: Graph Filtering: remove edges by int8 type
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool is_valid_edge(int8_t src, int8_t dst) {
    return src != -1 && dst != -1;
}

extern "C" __global__ void kernel_entry(
    const int8_t* edges_src,
    const int8_t* edges_dst,
    int* edge_mask,
    int num_edges
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_edges) return;

    int8_t src = edges_src[idx];
    int8_t dst = edges_dst[idx];

    edge_mask[idx] = is_valid_edge(src, dst);
}
