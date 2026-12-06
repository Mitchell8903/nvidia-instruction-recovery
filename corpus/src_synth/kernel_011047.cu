// task: Filter double column for NaN values.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (isnan(input[idx])) {
        output[idx] = 0.0; // Replace NaN with 0
    } else {
        output[idx] = input[idx];
    }
}
