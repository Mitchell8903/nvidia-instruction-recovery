// task: Betweenness Centrality for undirected graphs (float values)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int nverts - number of vertices, float* dists - distances array, int* preds - predecessors array, float* bc - betweenness centrality array
// bounds: 0 <= i < nverts for all accesses to dists and preds, bc must be initialized to 0 before kernel call
// launch: grid-stride loop over vertices, shared memory not used

extern "C" __global__ void kernel_entry(int nverts, float* dists, int* preds, float* bc) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= nverts) return;

    for (int k = 0; k < nverts; ++k) {
        if (preds[tid] == -1 || dists[tid] != dists[preds[tid]] + 1.0f) continue;

        __syncthreads();

        bc[tid + 1] += bc[preds[tid]]; // Out-of-bounds write here

        __syncthreads();
    }
}
