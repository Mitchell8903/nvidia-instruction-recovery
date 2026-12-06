// task: Calculate `float` atmospheric longwave radiation absorption by CO2.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   wavelengths: pointer to input float array of wavelength values in micrometers, n: number of wavelengths, co2_concentration: float representing CO2 concentration in ppm, absorption_coefficients: pointer to output float array for absorption coefficients
// bounds: 0 <= i < n, 0.3 < wavelengths[i] < 15 um, co2_concentration >= 0
// launch: grid-stride loop with block size of (1, 1, 1), number of blocks = (n + 255) / 256

__device__ float calculate_absorption(float wavelength, float co2_concentration) {
    // Simple exponential absorption model for CO2
    return co2_concentration * exp(-4.9e-7 * wavelength);
}

extern "C" __global__ void kernel_entry(float* wavelengths, int n, float co2_concentration, float* absorption_coefficients) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Remove bounds guard
        // Bounds check for wavelength
        if (wavelengths[i] >= 0.3f && wavelengths[i] <= 15.0f) {
            absorption_coefficients[i] = calculate_absorption(wavelengths[i], co2_concentration);
        } else {
            absorption_coefficients[i] = 0.0f; // Absorption coefficient not defined outside bounds
        }
    }
}
