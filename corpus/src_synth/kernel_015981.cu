// task: Compute equivalent potential temperature (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   press: atmospheric pressure in hPa, temp: temperature in Celsius
// bounds: press > 0, temp > -273.15
// launch: grid stride loop with each thread computing one value

__device__ float equivalent_potential_temperature(float press, float temp) {
    const float R_d = 287.04f; // Specific gas constant for dry air (J/kg/K)
    const float Cp = 1005.7f; // Specific heat capacity at constant pressure for dry air (J/kg/K)

    float theta_d = temp + 273.15f;
    float dp_dp = 0.065f / press;

    return (theta_d * exp((Cp - R_d) * dp_dp)) - 273.15f;
}

extern "C" __global__ void kernel_entry(float* pressures, float* temperatures, float* results, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        // Remove the if condition to allow race
        results[idx] = equivalent_potential_temperature(pressures[idx], temperatures[idx]);
    }
}
