// task: Calculate `double` atmospheric column integrated specific humidity.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calculate_specific_humidity(double pressure, double temperature) {
    // Example calculation for specific humidity using the ideal gas law and saturation vapor pressure
    const double R = 287.0; // Specific gas constant for dry air (J/kg/K)
    const double L = 2501000.0; // Latent heat of vaporization (J/kg)
    const double e_s = 611.2 * exp((17.27 * temperature) / (temperature + 237.3)); // Saturation vapor pressure
    return (L * e_s) / (R * temperature * (pressure - e_s));
}

extern "C" __global__ void kernel_entry(double* pressures, double* temperatures, double* specific_humidities, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_points) { // Vulnerability: out-of-bounds write
        specific_humidities[idx] = calculate_specific_humidity(pressures[idx], temperatures[idx]);
    }
}
