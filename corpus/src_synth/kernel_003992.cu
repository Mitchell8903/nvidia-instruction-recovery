// task: CC for very large sparse graphs (int component_ids)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_edgeSrc: source vertices of edges, d_edgeDst: destination vertices of edges, d_componentIds: input/output array of component IDs, nEdges: number of edges
// bounds: 0 <= d_edgeSrc[i], d_edgeDst[i] < V where V is the number of vertices
// launch: grid size * block size >= nEdges

extern "C" __global__ void kernel_entry(int* d_edgeSrc, int* d_edgeDst, int* d_componentIds, int nEdges) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx <= nEdges) { // Change here to introduce out-of-bounds write
        int src = d_edgeSrc[globalIdx];
        int dst = d_edgeDst[globalIdx];

        __syncthreads();
        int srcId = atomicMin(&d_componentIds[src], min(d_componentIds[src], d_componentIds[dst]));
        d_componentIds[src] = srcId;
        d_componentIds[dst] = srcId;

        __syncthreads();
    }
}
