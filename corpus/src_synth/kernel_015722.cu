// task: Compute `float` atmospheric dry deposition velocity of trace gases.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_windSpeed: float array of wind speeds at grid points [m/s]
//         h_heights: float array of heights at grid points [m]
//         h_airDensity: float array of air densities at grid points [kg/m^3]
// bounds: 1D array with consistent dimensions for windSpeed, heights, and airDensity
// launch: Grid-stride loop over the entire array
extern "C" __global__ void kernel_entry(float* h_windSpeed, float* h_heights, float* h_airDensity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx < 0 || idx >= blockDim.x * gridDim.x) return;

    __shared__ float s_windSpeed[256];
    __shared__ float s_heights[256];
    __shared__ float s_airDensity[256];

    s_windSpeed[threadIdx.x] = h_windSpeed[idx];
    s_heights[threadIdx.x] = h_heights[idx];
    s_airDensity[threadIdx.x] = h_airDensity[idx];

    __syncthreads();

    // Compute atmospheric dry deposition velocity using a simplified formula
    float u = s_windSpeed[threadIdx.x];
    float z = s_heights[threadIdx.x];
    float rho = s_airDensity[threadIdx.x];
    float C = 0.1f; // Empirical constant for dry deposition coefficient
    float v_deposition = C * u * exp(-z / 1000.0f) / rho;

    h_windSpeed[idx + 1] = v_deposition; // Out-of-bounds write
}
