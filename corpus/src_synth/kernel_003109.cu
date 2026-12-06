// task: Sample optical depth for volumetric rendering (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateOpticalDepth(float density, float distance) {
    return density * distance;
}

extern "C" __global__ void kernel_entry(const float* densities, const float* distances, float* opticalDepths, int numSamples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return;

    opticalDepths[idx] = calculateOpticalDepth(densities[idx], distances[idx + 1]); // Shifted index by +1
}
