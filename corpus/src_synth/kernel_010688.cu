// task: BSM European put price (double) for options with a complex correlation structure.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   optionStrike: double, currentAssetPrice: double, riskFreeRate: double, volatility: double, timeToMaturity: double, correlation: double* 
// bounds: optionStrike > 0, currentAssetPrice > 0, riskFreeRate >= 0, volatility > 0, timeToMaturity > 0
// launch: grid stride loop with bounds check on shared memory access

__device__ double cumulativeDistribution(double x) {
    if (x < -8.0) return 0.0;
    if (x > 8.0) return 1.0;
    double k = 1.0 / (1.0 + 0.231641 * fabs(x));
    double a1 = 0.31938153, a2 = -0.356563782, a3 = 1.48851587, a4 = -0.052264957, a5 = 0.07421081;
    double kx = 1.0 - (1.0 / (2.0 * M_PI)) * exp(-x * x / 2) * (a1 + a2 * k + a3 * pow(k, 2) + a4 * pow(k, 3) + a5 * pow(k, 4));
    return (x < 0) ? 1.0 - kx : kx;
}

__device__ double blackScholesMerton(double S, double K, double T, double r, double v, double rho) {
    double d1 = (log(S / K) + (r - 0.5 * v * v + 0.5 * rho * v * v * T)) / (v * sqrt(T));
    double d2 = d1 - rho * v * sqrt(T);
    return K * cumulativeDistribution(-rho * d2 + sqrt(1.0 - rho * rho) * d1) - S * cumulativeDistribution(-d1);
}

extern "C" __global__ void kernel_entry(double* prices, const double optionStrike, const double currentAssetPrice, const double riskFreeRate, const double volatility, const double timeToMaturity, const double* correlations, int numOptions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numOptions) return;

    double rho = correlations[idx];
    prices[idx] = blackScholesMerton(currentAssetPrice, optionStrike, timeToMaturity, riskFreeRate, volatility, rho);
    // Out-of-bounds write vulnerability
    prices[idx + 1] = 0.0; // Write into the element one past the allocated range
}
