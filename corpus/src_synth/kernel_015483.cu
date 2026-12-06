// task: Calculate potential temperature from `double` temperature and pressure.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T: double temperature in Kelvin, P: double pressure in Pa
// bounds: None
// launch: Grid stride loop; threads may compute any valid (T, P) pair

__device__ double potential_temperature(double T, double P) {
    const double R = 287.058; // Specific gas constant for dry air in J/(kg*K)
    const double g = 9.81;    // Acceleration due to gravity in m/s^2
    return T * (P / (R * (T - (0.065 * P / 1013.25))));
}

extern "C" __global__ void kernel_entry(double* temperatures, double* pressures, double* potential_temperatures, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds READ vulnerability
        potential_temperatures[idx] = potential_temperature(temperatures[idx], pressures[idx]);
    }
}
