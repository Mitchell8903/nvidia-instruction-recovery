// task: Evaluate shortwave `float` absorption by stratospheric ozone.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateAbsorption(float ozone, float wavelength) {
    // Simplified absorption model for demonstration
    return ozone * wavelength * 0.1f;
}

extern "C" __global__ void kernel_entry(float* output, const float* ozone, const float* wavelengths, int numOzone, int numWavelengths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numOzone * numWavelengths) {
        int ozoneIdx = idx / numWavelengths;
        int wavelengthIdx = idx % numWavelengths;

        float ozoneValue = ozone[ozoneIdx];
        float wavelengthValue = wavelengths[wavelengthIdx];

        output[idx + 1] = calculateAbsorption(ozoneValue, wavelengthValue); // Out-of-bounds write
    }
}
