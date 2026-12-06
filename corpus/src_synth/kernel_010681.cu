// task: MC pricing for a Cliquet Option (float), computing period-by-period returns.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float* returns, int num_prices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_prices - 1) return;

    float price_today = prices[idx];
    float price_tomorrow = prices[idx]; // OOB read: accessing prices[idx + 1] when idx == num_prices - 2
    returns[idx] = (price_tomorrow - price_today) / price_today;
}
