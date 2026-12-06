// task: Segment points based on height range (float, define min/max Z, output mask)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: input points with float coordinates
//         mask: output mask indicating segmentation
//         minZ: minimum Z value for segmentation
//         maxZ: maximum Z value for segmentation
// bounds: points must be aligned to 16 bytes, at least one point per block
// launch: grid-stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float* points, char* mask, float minZ, float maxZ) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= blockDim.x * gridDim.x) return;

    long long globalIndex = static_cast<long long>(index);
    if (globalIndex >= 0 && globalIndex < blockDim.x * gridDim.x) {
        float z = points[3 * globalIndex + 2];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        mask[index] = (z >= minZ && z <= maxZ) ? 1 : 0;
    }
}
