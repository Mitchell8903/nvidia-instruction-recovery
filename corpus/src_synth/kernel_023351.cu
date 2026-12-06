// task: Romberg Integration (first Richardson step) for double exponential function (exp(x)) with shared memory reduction with error estimation (Runge's rule)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_values - input array of x values (double)
//         y_values - output array of exp(x) values (double)
// bounds: x_values and y_values are valid for indices [0, gridDim.x * blockDim.x)
// launch: at least 1 block with 1 or more threads

extern "C" __global__ void kernel_entry(double* x_values, double* y_values) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute exp(x) using the double exponential function
    y_values[idx] = exp(x_values[idx]);
}
