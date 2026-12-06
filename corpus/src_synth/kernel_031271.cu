// task: Compute capillary pressure from saturation using Leverett J-function (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   s: saturation [0,1]
// bounds: 0 <= s <= 1
// launch: grid-stride loop over s values
extern "C" __global__ void kernel_entry(double* capillary_pressure, double* saturation, int num_s_values)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_s_values) return;

    double s = saturation[idx];
    if (s < 0.0 || s > 1.0) {
        capillary_pressure[idx] = -1.0; // Invalid saturation value
        return;
    }

    const double j_param = 0.3; // Example J-parameter, can be adjusted

    // Leverett J-function: J(s) = (2 * asin(sqrt(s))) / pi
    double J_s = (2.0 * asin(sqrt(s))) / M_PI;

    // Capillary pressure: p_c = J(s)^n * s^(m-n)
    const double n = 2.0; // Example exponent, can be adjusted
    const double m = 1.5; // Example exponent, can be adjusted
    double cap_p = pow(J_s, n) * pow(s, m - n);

    // Race condition introduced by missing __syncthreads()
    capillary_pressure[idx] = cap_p;
}
