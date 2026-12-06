// task: Evaluate shortwave `float` absorption by tropospheric aerosols.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* absorption: output array for absorption values
// bounds: grid size must be at least as large as the number of elements to process
// launch: 1D launch with grid size equal to the number of elements

__device__ float absorption_coefficient(float wavelength) {
    // Placeholder for actual absorption coefficient calculation
    return exp(-0.5 * wavelength * wavelength);
}

extern "C" __global__ void kernel_entry(float* absorption, const float* wavelengths, int num_wavelengths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_wavelengths) return;

    // Bounds check
    if (idx < 0 || idx >= num_wavelengths) return;

    // Calculate absorption coefficient
    float coeff = absorption_coefficient(wavelengths[idx]);

    // Write result to output array with out-of-bounds write
    absorption[idx + 1] = coeff; // Shifted by +1
}
