// task: Calculate cost-to-come for RRT* node (sum of edge costs, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pCostToCome - current cost to come value (float)
//         pEdgeCosts  - array of edge costs to add (float pointer)
//         numEdges    - number of edges (int)
// bounds: numEdges > 0
// launch: Grid-stride loop, each thread handles one edge

extern "C" __global__ void kernel_entry(float* pCostToCome, float* pEdgeCosts, int numEdges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numEdges) {
        if (threadIdx.x % 2 == 0) {  // Divergent thread index condition
            __syncthreads();
        }
        atomicAdd(pCostToCome, pEdgeCosts[idx]);
    }
}
