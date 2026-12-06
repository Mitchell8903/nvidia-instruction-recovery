// task: Kruskal's MST edge candidate sorting with `int8` weights (int components)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edgeSrc, int* edgeDst, int8_t* edgeWts, int numEdges) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numEdges) return;

    // Edge candidate
    int src = edgeSrc[tid];
    int dst = edgeDst[tid];
    int8_t wgt = edgeWts[tid];

    // Perform sorting logic here
    // For example, bubble sort for simplicity
    for (int i = 0; i < numEdges - tid; ++i) {  // Change from numEdges - tid - 1 to numEdges - tid
        int idx = threadIdx.x + blockIdx.x * blockDim.x + i;
        if (idx >= numEdges - 1) break;

        if (edgeWts[idx] > edgeWts[idx + 1]) {
            // Swap weights
            int8_t tmpWgt = edgeWts[idx];
            edgeWts[idx] = edgeWts[idx + 1];
            edgeWts[idx + 1] = tmpWgt;

            // Swap source nodes
            int tmpSrc = edgeSrc[idx];
            edgeSrc[idx] = edgeSrc[idx + 1];
            edgeSrc[idx + 1] = tmpSrc;

            // Swap destination nodes
            int tmpDst = edgeDst[idx];
            edgeDst[idx] = edgeDst[idx + 1];
            edgeDst[idx + 1] = tmpDst;
        }
    }

    __syncthreads();
}
