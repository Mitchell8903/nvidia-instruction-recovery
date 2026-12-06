// task: Interpolate electron density from a coarse grid to a fine grid, linear interpolation, float.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* coarseData, float* fineData, int coarseSize, int fineSize) {
    int fineIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (fineIdx >= fineSize) return;

    int coarseIdx1 = fineIdx / 2;
    float t = fmodf(fineIdx, 2.0f);
    float coarseVal1 = coarseData[coarseIdx1];
    float coarseVal2 = coarseData[min(coarseIdx1 + 1, coarseSize - 1)];

    fineData[fineIdx] = interpolate(coarseVal1, coarseVal2, t);
    fineData[fineIdx + 1] = 0.0f; // Out-of-bounds write
}
