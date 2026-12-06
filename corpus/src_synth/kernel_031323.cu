// task: Calculate Biot coefficient for poroelasticity (double, from Poisson's ratio)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   E - Young's modulus [Pa], nu - Poisson's ratio []
// bounds: E > 0, -0.5 <= nu <= 0.5
// launch: grid-stride loop

__device__ double biot_coefficient(double E, double nu) {
    return (1.0 - 2.0 * nu) / (E * (1.0 + nu));
}

extern "C" __global__ void kernel_entry(const double* E_arr, const double* nu_arr, double* result, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    double E = E_arr[idx];
    double nu = nu_arr[idx];

    if (E <= 0.0 || nu < -0.5 || nu > 0.5) {
        result[idx] = NAN; // Handle invalid inputs
    } else {
        result[idx] = biot_coefficient(E, nu);
    }
}
