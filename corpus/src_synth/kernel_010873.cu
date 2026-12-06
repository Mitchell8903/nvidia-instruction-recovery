// task: Calculate Netting Set Exposure (float, sum of exposures within netting set)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateExposure(float exposure, int nettingSetId, int maxNettingSets) {
    return exposure * (nettingSetId >= 0 && nettingSetId < maxNettingSets ? 1.0f : 0.0f);
}

extern "C" __global__ void kernel_entry(float* exposures, float* results, int* nettingSetIds, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        int nettingSetId = nettingSetIds[idx];
        float exposure = exposures[idx];
        results[idx + 1] = calculateExposure(exposure, nettingSetId, count); // Out-of-bounds write
    }
}
