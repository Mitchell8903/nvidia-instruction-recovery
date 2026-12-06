// task: Merge BVH trees from multiple threads/blocks into a single scene BVH (int BVH_roots, global memory).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   BVH_roots: number of BVH roots to merge; global BVH_roots array
// bounds: BVH_roots > 0; BVH_roots fits within block size
// launch: 1 block with grid stride loop

extern "C" __global__ void kernel_entry(int* BVH_roots) {
    int tid = threadIdx.x;
    if (tid >= BVH_roots[0]) return;

    for (int i = tid; i <= BVH_roots[0]; i += blockDim.x) { // Change to i <= BVH_roots[0]
        // Merge logic here
        // Example: merge BVHs[i] and BVHs[i+1]
        // int result_index = atomicAdd(BVH_roots, 1);
        // BVH_roots[result_index] = merged_BVH;
    }
}
