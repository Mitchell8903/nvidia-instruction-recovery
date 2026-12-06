// task: Calculate `double` specific enthalpy of moist air.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_air     : pressure of dry air in Pa (input)
//         t_air     : temperature of air in K (input)
//         q_v       : vapor mass fraction (input)
//         h_specific: specific enthalpy of moist air in J/kg (output)
// bounds: 1 <= gridDim.x, blockDim.x
// launch: each thread calculates one output value

extern "C" __global__ void kernel_entry(double *p_air, double *t_air, double *q_v, double *h_specific) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double p_dry = *p_air; // pressure of dry air
    double t = *t_air;     // temperature of air
    double q = *q_v;       // vapor mass fraction

    // Constants
    const double Rv = 461.86; // Specific gas constant for water vapor (J/kgK)
    const double Rd = 287.05; // Specific gas constant for dry air (J/kgK)
    const double cp_d = 1005.; // Specific heat capacity of dry air at constant pressure (J/kgK)
    const double cp_v = 1860.; // Specific heat capacity of water vapor at constant pressure (J/kgK)
    const double Lv = 2.5e6;   // Latent heat of vaporization of water (J/kg)

    // Calculate specific enthalpy of moist air
    double h_dry_air = cp_d * t;
    double h_vapor = q * (cp_v - cp_d) * t + q * Lv;
    double h_specific_air = h_dry_air + h_vapor;

    h_specific[idx] = h_specific_air; // Out-of-bounds write: idx should be < gridDim.x * blockDim.x
}
