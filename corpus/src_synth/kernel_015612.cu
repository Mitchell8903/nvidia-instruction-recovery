// task: Calculate `float` atmospheric virtual potential temperature.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateVirtualTemperature(float dryPotentialTemp, float mixingRatio) {
    const float gasConstant = 287.05f; // J/(kg·K)
    const float specificHeat = 1004.0f; // J/(kg·K)

    if (dryPotentialTemp <= 0.0f || mixingRatio < 0.0f) {
        return -1.0f;
    }

    float virtualPotentialTemp = dryPotentialTemp * (1.0f + (0.608f * mixingRatio)) / (1.0f + mixingRatio);
    virtualPotentialTemp *= gasConstant / specificHeat;

    return virtualPotentialTemp;
}

extern "C" __global__ void kernel_entry(float* output, const float* dryPotentials, const float* mixings, int count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(count)) {
        return;
    }

    // Vulnerability: Out-of-bounds read
    output[index] = calculateVirtualTemperature(dryPotentials[index], mixings[index + 1]); // Shifted by +1
}
