// task: Batch process multiple edge flips concurrently with collision detection (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edgeCount: number of edges to flip
//         srcEdges:  input edges in [src, dst] pairs
//         dstEdges:  output edges in [dst, src] pairs
// bounds: srcEdges and dstEdges are large enough to hold all results
// launch: gridDim.x * blockDim.x should be at least edgeCount
extern "C" __global__ void kernel_entry(int edgeCount, const float* srcEdges, float* dstEdges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= edgeCount) return;

    // Bounds check for safety
    if (idx < 0 || idx >= edgeCount) return;

    // Load source and destination edges
    int src = __float_as_int(srcEdges[2 * idx]);
    int dst = __float_as_int(srcEdges[2 * idx + 1]);

    // Perform the flip
    dstEdges[2 * idx] = __int_as_float(dst);
    dstEdges[2 * idx + 1] = __int_as_float(src);

    // Explicit synchronization to ensure correctness under varying launch configs
    __syncthreads();
}
