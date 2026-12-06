// task: Perform a block-wise inverse square root of a sparse matrix, using iterative method, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_data: pointer to the input sparse matrix data (double)
// bounds: gridDim.x * blockDim.x = size of the sparse matrix data
// launch: 1D launch with at least one block

__device__ double inv_sqrt(double x) {
    double a = x;
    double b = 0.5 * x;
    int i = 0;

    while (i < 20) { // Maximum iterations to approximate inverse square root
        a = 0.5 * (a + b);
        b = x / a;
        i++;
    }

    return a;
}

extern "C" __global__ void kernel_entry(const double* d_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Remove bounds guard
        double value = d_data[idx + 1]; // Shift read index by +1
        double result = inv_sqrt(value);
        // Store the result or perform further operations
    }
}
