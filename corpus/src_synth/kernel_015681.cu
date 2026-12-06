// task: Calculate `double` atmospheric equivalent potential temperature from `float` inputs.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p0: surface pressure in hPa, t0: surface temperature in K, q0: specific humidity in g/kg
// bounds: p0 > 0, t0 > 0, q0 >= 0
// launch: grid stride loop over output array ote, block size (Bx, By) should be small enough to fit all shared memory
extern "C" __global__ void kernel_entry(double* ote, const float* p0, const float* t0, const float* q0, int num_points)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    double p = p0[idx];
    double t = t0[idx];
    double q = q0[idx];

    // Constants
    const double cp_dry = 1005.7; // specific heat capacity of dry air at constant pressure in J/kg/K
    const double cp_vap = 1860.0; // specific heat capacity of water vapor at constant pressure in J/kg/K
    const double cp_wet = cp_dry + q * (cp_vap - cp_dry); // specific heat capacity of moist air
    const double r_d = 287.05; // gas constant for dry air in J/kg/K
    const double r_v = 461.59; // gas constant for water vapor in J/kg/K
    const double r = (1 - q) * r_d + q * r_v; // specific gas constant for moist air

    // Calculate equivalent potential temperature
    double theta_e = t / pow(p / 100000.0, r / cp_wet);

    ote[idx] = theta_e;
}
