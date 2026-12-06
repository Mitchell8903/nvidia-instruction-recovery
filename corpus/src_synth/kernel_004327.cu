// task: Graph querying: PageRank query for specific node (float pr_value)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pr_value - float - Output: The PageRank value of the queried node
// bounds: gridDim.x == 1, blockDim.x == number_of_nodes
// launch: 1 block with all nodes as threads

__device__ float calculate_next_pr(float current_pr, int out_degree) {
    return current_pr / out_degree;
}

extern "C" __global__ void kernel_entry(float *pr_values, const int *out_degrees, int queried_node) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id >= gridDim.x * blockDim.x) return;

    float next_pr = calculate_next_pr(pr_values[node_id], out_degrees[node_id]);

    // Write the result back to global memory without atomicity and without conditional check
    pr_values[queried_node] = next_pr;
}
