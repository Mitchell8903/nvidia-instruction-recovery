// task: Batch price American puts using binomial tree (double, array of options).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   optionPrices[optionCount]: prices to be updated in place
// bounds: optionCount > 0, optionPrices is at least (optionCount + 1) * (optionCount + 1)
// launch: gridDim.x = ceil(optionCount / blockDim.x), blockDim.x <= optionCount

__device__ double binomial_price(double* optionPrices, double S, double K, double T, double r, double sigma, int steps) {
    double dt = T / steps;
    double u = exp(sigma * sqrt(dt));
    double d = 1 / u;
    double p = (exp(r * dt) - d) / (u - d);
    for (int i = 0; i <= steps; ++i) {
        optionPrices[steps * i + i] = max(K - S * pow(d, steps - i) * pow(u, i), 0.0);
    }
    for (int j = steps - 1; j >= 0; --j) {
        for (int i = 0; i <= j; ++i) {
            optionPrices[j * (j + 1) / 2 + i] = exp(-r * dt) * (p * optionPrices[(j + 1) * (j + 2) / 2 + i] + (1 - p) * optionPrices[(j + 1) * (j + 2) / 2 + i + 1]);
        }
    }
    return optionPrices[0];
}

extern "C" __global__ void kernel_entry(double* optionPrices, double S, double K, double T, double r, double sigma, int steps, int optionCount) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < optionCount) {
        binomial_price(optionPrices + index * (optionCount + 1), S, K, T, r, sigma, steps);
    }
}
