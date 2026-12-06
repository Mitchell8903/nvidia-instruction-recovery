// task: Update rock heat conductivity based on temperature (double, linear model)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   k0: double, initial heat conductivity at 0°C
//         k1: double, rate of increase in heat conductivity per degree Celsius
//         temp: double, temperature in degrees Celsius
// bounds: k0 and k1 are non-negative, temp is within the range of a double
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(double* output, const double k0, const double k1, const double temp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed if (idx >= 1) guard
    output[0] = k0 + k1 * temp; // WAW race here: multiple threads could write to output[0]
}
