// task: Calculate 2D surface pressure tendency from surface energy balance (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_uwind: u wind speed at surface level (float)
//         d_vwind: v wind speed at surface level (float)
//         d_temp: temperature at surface level (float)
//         d_solar: solar radiation at surface level (double)
//         d_lat: latitude (degrees) (float)
//         d_psurf: surface pressure (Pa) (double)
//         d_pressure_tendency: output array for pressure tendency (double)
// bounds: 1 <= gridDim.x, blockDim.x <= 256
// launch: min(gridDim.x * blockDim.x, num_cells)

extern "C" __global__ void kernel_entry(
    const float* d_uwind,
    const float* d_vwind,
    const float* d_temp,
    const double* d_solar,
    const float* d_lat,
    const double* d_psurf,
    double* d_pressure_tendency
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Constants
    const double cp = 1005.7; // Specific heat capacity of air at constant pressure [J/(kg*K)]
    const double g = 9.81;   // Acceleration due to gravity [m/s^2]
    const double Lv = 2430.0; // Latent heat of vaporization [J/kg]

    // Load data
    float uwind = d_uwind[idx];
    float vwind = d_vwind[idx];
    float temp = d_temp[idx];
    double solar = d_solar[idx];
    float lat = d_lat[idx];
    double psurf = d_psurf[idx];

    // Calculate wind speed squared
    double wsq = uwind * uwind + vwind * vwind;

    // Calculate pressure tendency (simplified surface energy balance)
    double pressure_tendency = cp * temp * wsq / g - Lv * solar / (cp * psurf) * sin(lat * M_PI / 180.0);

    // Store result
    d_pressure_tendency[idx] = pressure_tendency;
}
