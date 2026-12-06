// task: Subgraph counting: count paths of length 3 (int paths)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int nNodes, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bid2D = blockIdx.y;

    extern __shared__ int sharedGraph[];

    // Load graph data into shared memory
    long long globalIndex = (long long)bid2D * nNodes * nNodes + (long long)tid * nNodes;
    for (int i = 0; i < nNodes; ++i) {
        sharedGraph[tid * nNodes + i] = graph[globalIndex + i];
    }
    __syncthreads();

    int count = 0;

    // Grid-stride loop to avoid bank conflicts
    for (long long node = bid2D; node < nNodes; node += gridDim.y) {
        for (int j = 0; j < nNodes; ++j) {
            if (sharedGraph[node * nNodes + j] != 0) {
                for (int k = 0; k < nNodes; ++k) {
                    if (sharedGraph[j * nNodes + k] != 0 && sharedGraph[node * nNodes + k] != 0) {
                        count++;
                    }
                }
            }
        }
    }

    // Write result to global memory
    atomicAdd(result, count);
}
