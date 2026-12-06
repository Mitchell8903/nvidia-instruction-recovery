// task: Compute `float` geopotential height from pressure levels.
// injection_type: safe

#include <cuda_runtime.h>

// args:   press: input pressure levels in Pascals (float)
//         temp:  input temperature levels in Kelvin (float)
//         dpdz:  output geopotential height increments in meters (float)
// bounds: grid size matches the number of pressure/temp/height levels
// launch: one thread per level, block and grid sizes should match

extern "C" __global__ void kernel_entry(float* press, float* temp, float* dpdz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x * gridDim.x) return; // bounds check

    const float P0 = 101325.0f; // Reference pressure in Pa
    const float g = 9.81f;     // Acceleration due to gravity in m/s^2
    const float Rd = 287.04f;   // Specific gas constant for dry air in J/kg*K

    // Calculate geopotential height increment using the barometric formula
    dpdz[idx] = g * (log(P0 / press[idx]) - temp[idx] * log(Rd / (Rd + Rd * log(press[idx] / P0)))) / (Rd + Rd * log(press[idx] / P0));
}
