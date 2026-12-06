// task: Evaluate longwave `float` atmospheric window radiation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   wavelength: input float array of wavelengths in microns
//         transmittance: output float array to store calculated transmittances
// bounds: wavelength and transmittance arrays have same length n
// launch: 1D block size, grid stride loop

__device__ float planck(float lambda) {
    const float h = 6.62607e-34f; // Planck's constant
    const float c = 2.99792e8f;  // Speed of light
    const float k = 1.38065e-23f; // Boltzmann constant
    const float T = 296.0f;        // Temperature in Kelvin (room temperature)
    
    return (2 * h * c * c) / (lambda * lambda * lambda * lambda *
                              exp((h * c) / (lambda * k * T)) - 1);
}

extern "C" __global__ void kernel_entry(float* wavelength, float* transmittance, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;
    
    float lambda = wavelength[idx];
    float T = planck(lambda);
    
    // Calculate transmittance based on Planck function
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    transmittance[idx] = 1.0f / (1.0f + exp(-T));
}
