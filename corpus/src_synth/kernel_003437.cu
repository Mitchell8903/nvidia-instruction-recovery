// task: Compute phase function and scattering for spectral rendering (float3, wavelength-dependent)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data containing wavelengths and positions, out_data: output phase and scattering data
// bounds: in_data is accessed with index [x * 4 + y * width * 4], out_data is accessed similarly
// launch: grid stride loop for x and y

__device__ float computePhase(float wavelength) {
    // Simplified phase computation (replace with actual formula)
    return sin(wavelength);
}

__device__ float computeScattering(float wavelength) {
    // Simplified scattering computation (replace with actual formula)
    return 1.0f / wavelength;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = x * 4 + y * width * 4;
    float wavelength = in_data[idx];

    out_data[idx] = computePhase(wavelength);
    out_data[idx + 1] = computeScattering(wavelength);
    out_data[idx + 2] = in_data[idx]; // OOB read
}
