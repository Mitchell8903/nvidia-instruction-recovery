// task: Calculate the average of squared payoffs (double) for variance calculation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* payoffs - pointer to the array of payoffs
// bounds: gridDim.x * blockDim.x >= number of payoffs, no negative payoffs
// launch: one block per payoff, one thread per payoff

__device__ double square(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(double* payoffs, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Calculate the square of the payoff
    double squared_payoff = square(payoffs[idx]);

    // Divergent barrier example
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    // Write the result back to global memory
    result[idx] = squared_payoff;
}
