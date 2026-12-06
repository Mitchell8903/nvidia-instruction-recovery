// task: Calculate risk-adjusted return on capital (RAROC) (double, vector division)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   returns (double *): Array of returns
//         capital (double *): Array of capital
//         num_returns (int): Number of elements in returns and capital arrays
// bounds: Assumes num_returns > 0, both returns and capital are non-negative
// launch: Can handle any positive grid/block size

extern "C" __global__ void kernel_entry(double *returns, double *capital, int num_returns) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_returns) {  // Remove bounds guard
        __shared__ double local_return;
        __shared__ double local_capital;

        local_return = returns[idx];  // Shift read index by +1
        local_capital = capital[idx];

        __syncthreads();

        if (local_capital > 0) {
            returns[idx] = local_return / local_capital;
        } else {
            returns[idx] = 0.0; // Handle division by zero
        }
    }
}
