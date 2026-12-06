// task: Batched element-wise tanh applied out-of-place for double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input (double*): Input array of elements to apply tanh to.
//         output (double*): Output array to store the results.
//         count (int): Number of elements in the arrays.
// bounds: input and output must be valid pointers for count elements.
// launch: 1D grid, 1D block, grid stride loop.

__device__ double tanh(double x) {
    if (x < -20.0) return -1.0;
    if (x > 20.0) return 1.0;
    double e = exp(-2 * x);
    return (1 - e) / (1 + e);
}

extern "C" __global__ void kernel_entry(double* input, double* output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    double value = tanh(input[idx]);
    // Removed __syncthreads()
    output[idx] = value;
}
