// task: CC for large graphs using `int8` component IDs (int8 labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   graphNodes: number of nodes in the graph, labels: pointer to int8_t component IDs for each node, distances: output float array for storing distances between nodes
// bounds: graphNodes > 0, labels is valid for [0, graphNodes)
// launch: gridDim.x * blockDim.x >= graphNodes
extern "C" __global__ void kernel_entry(int graphNodes, const int8_t* labels, float* distances) {
    long long nodeIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeIdx >= graphNodes) return;

    distances[nodeIdx] = 0.0f; // Initialize distance to self as 0

    for (long long otherNodeIdx = 0; otherNodeIdx < graphNodes; ++otherNodeIdx) {
        if (otherNodeIdx == nodeIdx) continue;

        if (labels[nodeIdx] != labels[otherNodeIdx]) {
            distances[nodeIdx + 1] += 1.0f; // Out-of-bounds write
        }
    }

    __syncthreads();
}
