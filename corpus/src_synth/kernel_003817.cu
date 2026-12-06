// task: CC label propagation with explicit global sync points between iterations (int labels)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gLabels: input/output array of labels, nNodes: number of nodes, nNeighbors: max neighbors per node, offsets: pointer to neighbor offsets, neighbors: pointer to neighbor list
// bounds: gLabels is at least nNodes elements long, offsets[0] = 0, offsets[nNodes] = total neighbors, each element in neighbors within its range
// launch: 1 block with 256 threads

__device__ int getLabel(int* labels, int node) {
    return labels[node];
}

__device__ void setLabel(int* labels, int node, int label) {
    // Vulnerability injection: removed atomicWrite protection
    labels[node] = label;
}

extern "C" __global__ void kernel_entry(int* gLabels, int nNodes, int nNeighbors, const int* offsets, const int* neighbors) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= nNodes) return;

    int currentLabel = getLabel(gLabels, index);
    int newLabel = -1;

    for (int offset = offsets[index]; offset < offsets[index + 1]; ++offset) {
        int neighbor = neighbors[offset];
        int label = getLabel(gLabels, neighbor);
        if (label == currentLabel && newLabel == -1) {
            newLabel = label;
        }
    }

    // Vulnerability injection: removed conditional write serialization
    setLabel(gLabels, index, newLabel);

    __syncthreads();
}
