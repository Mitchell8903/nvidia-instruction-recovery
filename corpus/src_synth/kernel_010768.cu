// task: Calculate Asian Call option payoff (float, arithmetic average)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prices - array of stock prices, n - number of prices, strike - strike price for the option
// bounds: prices is not null, n > 0, strike >= 0
// launch: grid stride loop over prices

extern "C" __global__ void kernel_entry(float* prices, int n, float strike) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i <= idx; ++i) {
            sum += prices[i];
        }
        float avg = sum / (idx + 1);
        __syncthreads(); // Remove this barrier
        if (avg > strike) {
            prices[idx] = avg - strike;
        } else {
            prices[idx] = 0.0f;
        }
    }
}
