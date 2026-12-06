// task: Update well control based on economic model (double, optimize injection/production rates)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* pressures - array of pressure values at each well
// bounds: pressures array is valid for 0 <= idx < num_wells
// launch: gridDim.x = (num_wells + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(double* pressures) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check
    double current_pressure = pressures[idx]; // Out-of-bounds READ here

    double adjusted_pressure = current_pressure * 1.05; // Simplified example

    pressures[idx] = adjusted_pressure;
}
