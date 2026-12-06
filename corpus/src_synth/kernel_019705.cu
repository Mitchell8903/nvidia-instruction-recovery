// task: Compute L2 distance between two double descriptor vectors (warp-level sum).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   desc1 - pointer to the first descriptor vector
//         desc2 - pointer to the second descriptor vector
//         n     - number of elements in each descriptor vector
// bounds: desc1 and desc2 must be aligned to double alignment, n > 0
// launch: 2D grid (blockDim.x, blockDim.y, 1) with grid size determined by n

__device__ __forceinline__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 32; offset >>= 1) {
        if (val >= 0.0) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
    }
    for (int offset = 32; offset > 0; offset >>= 1) {
        if (val >= 0.0) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
    }
    return val;
}

extern "C" __global__ void kernel_entry(double* desc1, double* desc2, int n, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    double diff = desc1[idx] - desc2[idx];
    diff = warp_reduce(diff);
    
    if (threadIdx.x == 0) {
        atomicAdd(result, diff * diff); // Original line
    }
}
