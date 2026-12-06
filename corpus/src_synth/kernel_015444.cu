// task: Compute `float` radiation intensity at specific wavelengths using `texture memory`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* out - output array of computed radiation intensities
// bounds: out must be allocated with size >= num_wavelengths
// launch: num_blocks * block_size == num_wavelengths, 1D grid and block

__device__ float calculate_intensity(float wavelength) {
    // Dummy intensity calculation based on wavelength
    return wavelength * wavelength;
}

extern "C" __global__ void kernel_entry(float* out, float* wavelengths, int num_wavelengths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_wavelengths) {
        float wavelength = wavelengths[idx];
        out[idx] = calculate_intensity(wavelength);
    }
}
