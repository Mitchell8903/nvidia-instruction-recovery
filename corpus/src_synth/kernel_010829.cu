// task: Binomial tree option pricing (double, single step calculation per node)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   price: current stock price
// bounds: 0 <= price < 2^31 - 1
// launch: grid stride loop over nodes
extern "C" __global__ void kernel_entry(double* price, double strike, double riskFreeRate, double dividendYield, double volatility, int steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= steps) return;

    double upFactor = exp(volatility * sqrt(1.0 / steps));
    double downFactor = 1.0 / upFactor;
    double riskNeutralProb = (exp((riskFreeRate - dividendYield) * sqrt(1.0 / steps)) - downFactor) / (upFactor - downFactor);

    if (idx == 0) {
        price[idx] = max(price[idx], strike);
    } else {
        long long parentIdx = idx / 2;
        double upPrice = price[parentIdx + 1];
        double downPrice = price[parentIdx];
        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
        price[idx] = exp(-riskFreeRate * sqrt(1.0 / steps)) * (riskNeutralProb * upPrice + (1 - riskNeutralProb) * downPrice);
    }
}
