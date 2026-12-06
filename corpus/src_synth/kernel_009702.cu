// task: Calculate protein abundance using TMT/iTRAQ ratios (float, robust statistics)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ratios: input array of TMT/iTRAQ ratios, nRatio: number of ratios, out: output array for abundance estimates
// bounds: 0 <= i < nRatio, ratios[i] > 0.0
// launch: 1D grid, 256 threads per block

__device__ float calculateAbundance(float ratio) {
    // Robust statistics using the interquartile range (IQR)
    const float q1 = 0.25f;
    const float q3 = 0.75f;
    if (ratio < q1) return q1 * ratio / q1;
    else if (ratio > q3) return q3 + (ratio - q3) * (q3 - q1) / (q3 - q1);
    else return ratio;
}

extern "C" __global__ void kernel_entry(float* ratios, int nRatio, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nRatio) return;

    float ratio = ratios[idx];
    float abundance = calculateAbundance(ratio);

    out[idx] = abundance;
}
