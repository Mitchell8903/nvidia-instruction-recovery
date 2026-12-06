// task: CC label propagation for `int8` node IDs (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nodes: input int8_t array of node IDs, labels: output int32_t array of labels
// bounds: nodes and labels must have the same length, non-negative values only
// launch: block size must be 512, grid size determined by the number of nodes

extern "C" __global__ void kernel_entry(int8_t* nodes, int32_t* labels, int numNodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes) return;

    int currentNodeID = nodes[idx];
    int maxLabel = 0;

    for (long long i = 0; i <= numNodes; ++i) { // Out-of-bounds write here
        if (nodes[i] == currentNodeID && labels[i] > maxLabel) {
            maxLabel = labels[i];
        }
    }

    __syncthreads();

    if (maxLabel > 0) {
        labels[idx] = maxLabel;
    } else {
        labels[idx] = 1; // default label if no neighbors
    }
}
