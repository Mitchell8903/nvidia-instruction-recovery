// task: Subgraph counting: count paths of length 2 (int paths)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* adjacency_matrix, int* result, int num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) {
        return;
    }

    int count = 0;

    for (int neighbor1 = 0; neighbor1 < num_nodes; ++neighbor1) {
        if (adjacency_matrix[node_id * num_nodes + neighbor1] == 1) {
            for (int neighbor2 = 0; neighbor2 <= num_nodes; ++neighbor2) { // Out-of-bounds read
                if (adjacency_matrix[neighbor1 * num_nodes + neighbor2] == 1 && neighbor2 != node_id) {
                    count++;
                }
            }
        }
    }

    atomicAdd(result, count);
}
