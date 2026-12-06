// task: Graph node degree calculation (int, adjacency list)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* degrees, int** adjLists, int* offsets, int numNodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numNodes) {
        return;
    }
    
    int offset = offsets[idx];
    int endOffset = offsets[idx + 1];
    
    degrees[idx] = endOffset - offset; // OOB write here
}
