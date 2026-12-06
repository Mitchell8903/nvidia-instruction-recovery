// task: Generate a consensus sequence from a variant calling graph (simple path).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* graph - input graph where each element is the index of the next node in the path, or -1 if there is no edge.
//         int nodes - total number of nodes in the graph.
// bounds: 0 <= graph[i] < nodes for all valid i
// launch: grid-stride loop over nodes, one block per node
extern "C" __global__ void kernel_entry(int* graph, int* output, int nodes) {
    int node = blockIdx.x;

    // Initialize the consensus sequence to an invalid value (e.g., -1)
    output[node] = -1;

    // Perform a grid-stride loop over the graph
    for (int i = node; i <= nodes; i += gridDim.x) { // Change '<' to '<='
        if (graph[i] == -1) {
            // If there is no edge, set the consensus sequence to the current node
            output[node] = i;
            break;
        }
    }

    __syncthreads();
}
