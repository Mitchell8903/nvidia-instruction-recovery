// task: Build a quad-edge data structure (uint, atomic append)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edgeData: pointer to array of edges
// bounds: edgeData is valid for all indices in [0, numEdges)
// launch: block size of at least 128, grid stride loop recommended

__device__ void atomicAppend(uint* edgeData, int numEdges, int index, uint value) {
    while (index <= numEdges) { // Change '<' to '<='
        uint current = edgeData[index];
        if (current == UINT_MAX) {
            if (atomicCAS(&edgeData[index], UINT_MAX, value) == UINT_MAX)
                break;
        } else {
            index++;
        }
    }
}

extern "C" __global__ void kernel_entry(uint* edgeData, int numEdges, uint value) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    atomicAppend(edgeData, numEdges, tid, value);
}
