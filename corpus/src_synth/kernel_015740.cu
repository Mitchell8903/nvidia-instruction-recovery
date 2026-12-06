// task: Determine `double` atmospheric temperature tendency from radiation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T1: double, initial temperature
// bounds: none
// launch: one block per temperature value
extern "C" __global__ void kernel_entry(double* d_T1) {
    const int idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    double T1 = d_T1[idx];
    double tendency = -0.5 * T1 * T1; // Simplified model for temperature tendency

    __syncthreads(); // Removed synchronization
    d_T1[idx] = T1 + tendency;
}
