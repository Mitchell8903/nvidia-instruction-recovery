// task: Calculate Black-Scholes Rho (double) for calls with different dividend yields.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *prices, double *dividends, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double price = prices[idx];
    double dividend = dividends[idx];

    // Black-Scholes Rho calculation for calls
    double rho = -price * dividend / 100.0;

    // Store the result in the same position as the input price
    prices[idx] = rho;
}
