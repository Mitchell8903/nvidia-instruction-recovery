// task: Graph merging: edge list concatenation (int edge_list)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edge_list1: pointer to the first edge list
//         edge_list2: pointer to the second edge list
//         num_edges1: number of edges in the first edge list
//         num_edges2: number of edges in the second edge list
//         output: pointer to the output edge list
// bounds: edge_list1, edge_list2 point to valid memory ranges
//         output points to a memory range large enough to hold num_edges1 + num_edges2 elements
// launch: grid stride loop, num_blocks * block_size = num_edges1 + num_edges2

extern "C" __global__ void kernel_entry(const int* edge_list1, const int* edge_list2, int num_edges1, int num_edges2, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_edges1) {
        output[idx] = edge_list1[idx];
    } else if (idx - num_edges1 < num_edges2) {
        output[idx] = edge_list2[idx - num_edges1];
    }
}
