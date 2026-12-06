// task: Calculate potential energy of an atmospheric column (double).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double calculatePressure(double height, double temperature) {
    // Simplified adiabatic lapse rate and standard atmospheric pressure at sea level
    const double R = 287.0; // Specific gas constant for dry air (J/(kg*K))
    const double g = 9.81;  // Acceleration due to gravity (m/s^2)
    const double L = -6.5e-3; // Adiabatic lapse rate (K/m)
    const double P0 = 101325.0; // Standard atmospheric pressure at sea level (Pa)

    double pressure = P0 * pow(1.0 - (L * height) / temperature, g / (R * L));
    return pressure;
}

extern "C" __global__ void kernel_entry(double* pressures, const double* heights, const double* temperatures, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= numPoints) { // One past the end of the allocated buffer
        pressures[idx] = calculatePressure(heights[idx], temperatures[idx]);
    }
}
