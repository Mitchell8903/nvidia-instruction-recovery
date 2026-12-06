// task: PageRank contribution aggregation using atomicAdd (float contrib)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   contrib - float array of contributions to be aggregated
// bounds: contrib is allocated with at least n elements, where n is the number of nodes
// launch: grid stride loop over all nodes

extern "C" __global__ void kernel_entry(float* contrib) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) {  // Introduce out-of-bounds read by extending the loop
        atomicAdd(&contrib[idx], 0.0f);
    }
}
