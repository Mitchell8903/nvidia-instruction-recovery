// task: MC pricing for an Asian call option (float), with a fixed strike and variable average.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float strike, int num_prices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_prices) return;

    long long sum = 0;
    for (int i = 0; i <= tid; ++i) {
        sum += prices[i];
    }
    float avg = static_cast<float>(sum) / (tid + 1);
    float payoff = max(avg - strike, 0.0f);

    // Injected WAW race
    prices[0] = payoff;
}
