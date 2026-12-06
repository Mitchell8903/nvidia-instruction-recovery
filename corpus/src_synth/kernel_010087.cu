// task: Estimate option Greek Gamma (double) by averaging three Monte Carlo prices (path re-use).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculateGamma(double price1, double price2, double price3) {
    return (price1 - 2.0 * price2 + price3) / (0.5 * 0.5); // Assuming a constant delta of 0.5 for simplicity
}

extern "C" __global__ void kernel_entry(double* gammaResult, const double* prices, int numPrices) {
    double sumGamma = 0.0;
    for (int i = 0; i < numPrices - 2; ++i) {
        sumGamma += calculateGamma(prices[i], prices[i + 1], prices[i + 2]);
    }
    *gammaResult = sumGamma / (numPrices - 3);
}
