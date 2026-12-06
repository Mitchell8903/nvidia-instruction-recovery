// task: Update time-to-maturity for an array of options (float, in-place).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prices: input option prices, maturities: input option maturities, timesToMaturity: output updated times to maturity
// bounds: prices and maturities are non-empty arrays of equal length
// launch: 1D launch with grid stride loop

__device__ float calculateTimeToMaturity(float price, float maturity) {
    return (maturity - price) / price;
}

extern "C" __global__ void kernel_entry(float *prices, float *maturities, float *timesToMaturity, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        timesToMaturity[idx] = calculateTimeToMaturity(prices[idx], maturities[idx]);
        timesToMaturity[idx] = 2.0f * calculateTimeToMaturity(prices[idx], maturities[idx]); // Injected WAW race
    }
}
