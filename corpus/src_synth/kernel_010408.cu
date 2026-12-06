// task: FDM pricing (American Put, double) with custom grid spacing.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* prices, float* stock_prices, int* option_times, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n * m)) return;

    int i = static_cast<int>(idx / m);
    int j = static_cast<int>(idx % m);

    float S = stock_prices[j];
    float t = option_times[i];

    // American Put option pricing
    prices[idx + 1] = max(0.0f, S - 100.0f); // Example payoff function with out-of-bounds write

    __syncthreads();
}
