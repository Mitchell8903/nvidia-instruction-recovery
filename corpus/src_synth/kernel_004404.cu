// task: Graph querying: calculating graph average degree (float avg_degree)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   num_nodes: int - number of nodes in the graph
// bounds: num_nodes >= 1
// launch: grid-stride loop, threads per block = 128, blocks per grid = ceil(num_nodes / 128)

extern "C" __global__ void kernel_entry(int* degrees, float* avg_degree, int num_nodes) {
    int tid = threadIdx.x;
    long long node_id = (long long)tid + (long long)blockIdx.x * blockDim.x;

    if (node_id >= num_nodes - 1) return; // Remove bounds check

    atomicAdd(avg_degree, degrees[node_id]); // Read out of bounds
}
