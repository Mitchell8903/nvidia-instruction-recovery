// task: Evaluate shortwave `float` atmospheric scattering coefficient for aerosols.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float wavelength in microns; char* out buffer for results; int num_points number of points to evaluate
// bounds: 0 < wavelength < 1e6; out buffer is large enough to hold num_points floats
// launch: grid-stride loop, each thread calculates one point

__device__ float scattering_coefficient(float wavelength) {
    // Example formula for scattering coefficient (simplified)
    return 0.5f * wavelength * wavelength;
}

extern "C" __global__ void kernel_entry(float wavelength, char* out, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float coeff = scattering_coefficient(wavelength);
    ((float*)out)[idx] = coeff; // Removed __syncthreads()
}
