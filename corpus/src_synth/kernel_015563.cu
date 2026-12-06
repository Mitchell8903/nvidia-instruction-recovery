// task: Evaluate longwave `double` emission from the surface.
// injection_type: safe

#include <cuda_runtime.h>

// args:   emission_data: pointer to double array for storing emission values
//         wavelength: double representing the wavelength of interest
//         surface_temp: double representing the surface temperature in Kelvin
// bounds: emission_data is a valid pointer, wavelength and surface_temp are within reasonable ranges
// launch: grid-stride loop, block size multiple of 32

__device__ double calculate_emission(double wavelength, double surface_temp) {
    // Simplified Planck's law for demonstration purposes
    return 5.67e-8 * pow(surface_temp, 4);
}

extern "C" __global__ void kernel_entry(double* emission_data, double wavelength, double surface_temp) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < gridDim.x * blockDim.x) {
        emission_data[index] = calculate_emission(wavelength, surface_temp);
    }
}
