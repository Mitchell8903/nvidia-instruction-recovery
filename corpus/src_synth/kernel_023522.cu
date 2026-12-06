// task: 2D finite difference for Black-Scholes PDE (double)
// injection_type: safe

#include <cuda_runtime.h>

__device__ double computeOptionPrice(double S, double K, double r, double sigma, double T) {
    return S * exp(-r * T);
}

extern "C" __global__ void kernel_entry(
    double* prices,
    char* flags,
    const double* underlying,
    const double* strike,
    const double* rate,
    const double* volatility,
    const double* time_to_maturity,
    int rows,
    int cols) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    long long row = idx / cols;
    long long col = idx % cols;

    if (col > 0 && col < cols - 1 && row > 0 && row < rows - 1) {
        double S = underlying[row * cols + col];
        double K = strike[row * cols + col];
        double r = rate[row * cols + col];
        double sigma = volatility[row * cols + col];
        double T = time_to_maturity[row * cols + col];

        double price = computeOptionPrice(S, K, r, sigma, T);
        prices[idx] = price;

        if (price > K) {
            flags[idx] = 1;
        } else {
            flags[idx] = 0;
        }
    }
}
