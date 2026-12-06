// task: Boruvka's MST with `__ballot_sync` for active components (int components)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edgeCount: int, number of edges in the graph
//         vertexCount: int, number of vertices in the graph
//         edges: int*, device array of edges [src, dst, weight]
//         components: int*, device array of component indices for each vertex
// bounds: edgeCount > 0, vertexCount > 0, edges[i] are valid indices
// launch: (vertexCount + blockDim.x - 1) / blockDim.x, 1

__device__ int findComponent(int* components, int index) {
    while (components[index] != index) {
        int parent = components[index];
        if (components[parent] == parent)
            return parent;
        index = parent;
    }
    return index;
}

extern "C" __global__ void kernel_entry(
    int edgeCount,
    int vertexCount,
    const int* edges,
    int* components
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= edgeCount)
        return;

    int src = edges[tid * 3];
    int dst = edges[tid * 3 + 1];
    int weight = edges[tid * 3 + 2];

    int srcComp = findComponent(components, src);
    int dstComp = findComponent(components, dst);

    if (srcComp != dstComp) {
        if (__ballot_sync(0xFFFFFFFF, srcComp < dstComp)) {
            components[srcComp] = dstComp; // Out-of-bounds write here
        } else {
            components[dstComp] = srcComp;
        }
    }
}
