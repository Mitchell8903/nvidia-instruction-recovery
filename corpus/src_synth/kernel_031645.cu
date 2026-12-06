// task: Power system stability boundary tracing (continuation power flow, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input_data - input data for the power flow calculation (double*), size N
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ double calculate_power_flow(double x) {
    // Simplified power flow calculation example
    return x * x - 2.0 * x + 1.0;
}

extern "C" __global__ void kernel_entry(double* d_input_data, double* d_output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(N)) {
        return;
    }

    // Perform power flow calculation
    double result = calculate_power_flow(d_input_data[idx + 1]);  // Out-of-bounds read

    // Store the result
    d_output_data[idx] = result;
}
