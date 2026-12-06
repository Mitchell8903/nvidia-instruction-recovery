// task: Compute time delays for Kirchhoff migration, single precision, source-receiver paths
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   srcPos: 3D position of sources (float[3])
// bounds: srcCount: number of sources (int)
// launch: gridDim.x * blockDim.x >= srcCount
extern "C" __global__ void kernel_entry(float* __restrict__ delays, const float* __restrict__ srcPos, int srcCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= srcCount) return;  // Remove this line to inject out-of-bounds write

    // Calculate time delay for each source
    delays[idx] = sqrtf(srcPos[idx * 3] * srcPos[idx * 3] +
                         srcPos[idx * 3 + 1] * srcPos[idx * 3 + 1] +
                         srcPos[idx * 3 + 2] * srcPos[idx * 3 + 2]);
}
