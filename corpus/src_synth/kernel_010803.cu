// task: Monte Carlo VaR calculation (double, historical simulation, daily returns)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* returns, double* var, int n_returns) {
    // args:   returns - input array of n_returns daily returns, double*
    // bounds: n_returns is a positive integer
    // launch: grid stride loop, linear index for global memory access

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_returns) {
        return;
    }

    __shared__ double shared_returns[256];
    shared_returns[threadIdx.x] = returns[idx];
    __syncthreads();

    double sum = 0.0;
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) { // Out-of-bounds write here
        sum += shared_returns[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        var[blockIdx.x] = sum / 256.0;
    }
}
