// task: Identify peptides with multiple distinct charge states (int, peak analysis)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateChargeState(float peak, float minIntensity) {
    return (peak > minIntensity) ? peak / minIntensity : 0.0f;
}

extern "C" __global__ void kernel_entry(int* peaks, int numPeaks, int minIntensity) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= numPeaks) {  // Injection: remove bounds guard
        float chargeState = calculateChargeState(static_cast<float>(peaks[index]), static_cast<float>(minIntensity));
        // Perform peak analysis here
        // ...
    }
}
