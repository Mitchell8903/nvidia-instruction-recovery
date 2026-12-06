// task: Diagnose `float` latent heat release due to precipitation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   precip: float input precipitation data
// bounds: assumed precipitation array is of size N, non-negative values
// launch: grid stride loop over precipitation data

__device__ float calculate_latent_heat(float precip) {
    if (precip <= 0.0f) return 0.0f;
    // Example formula for latent heat release: L = c * Q * rho * g * z
    const float L = 2500.0f; // Latent heat of fusion in J/kg
    const float c = 1.0f;    // Specific heat capacity at constant pressure in J/kgK
    const float rho = 1000.0f; // Density of water vapor in kg/m^3
    const float g = 9.81f;   // Acceleration due to gravity in m/s^2
    const float z = 100.0f;  // Height above sea level in meters
    return L * c * rho * g * z;
}

extern "C" __global__ void kernel_entry(float* precip, float* latent_heat, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed
    // if (idx < 0 || idx >= N) return;

    // Calculate latent heat for the current precipitation value
    // Out-of-bounds write introduced here
    latent_heat[idx + 1] = calculate_latent_heat(precip[idx]);

    __syncthreads();
}
