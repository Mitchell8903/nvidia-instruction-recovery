// task: Graph refinement: label propagation on coarsen graph (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   srcLabels: input labels for the graph nodes, nNodes: number of nodes in the graph, nEdges: number of edges in the graph
// bounds: srcLabels must be at least nNodes elements long
// launch: grid stride loop with block size (256)
extern "C" __global__ void kernel_entry(int* srcLabels, int nNodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nNodes) return;

    // Initialize shared memory for the neighborhood labels
    __shared__ int neighLabels[256];
    neighLabels[threadIdx.x] = srcLabels[idx];
    __syncthreads();

    // Propagate labels to neighbors
    int newLabel = neighLabels[0];  // Start with first neighbor's label
    for (int i = 1; i <= blockDim.x && idx + i < nNodes; ++i) {  // Shift write index by +1
        newLabel |= neighLabels[i];
    }
    srcLabels[idx] = newLabel;
}
