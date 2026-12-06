// task: Calculate Greek 'Delta' for European option using finite difference and MC (floats).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   price, strike, time, volatility, rate, div_yield, num_steps, num_samples
// bounds: time > 0, volatility > 0, rate >= div_yield, num_steps > 0, num_samples > 0
// launch: gridDim.x * blockDim.x should equal num_samples

extern "C" __global__ void kernel_entry(float* price, float strike, float time, float volatility, float rate, float div_yield, int num_steps, int num_samples) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_samples) return;

    float dt = time / num_steps;
    float u = exp(volatility * sqrtf(dt));
    float d = 1.0f / u;
    float p = (exp((rate - div_yield) * dt) + d) / (u - d);
    
    float S = price[idx];
    float option_value = 0.0f;

    for (int i = 0; i < num_steps; ++i) {
        int k = idx * num_steps + i;
        if (price[k] > strike) {
            option_value += exp(-rate * dt * (num_steps - i)) * price[k];
        }
    }

    option_value /= num_steps;

    float delta = 0.0f;
    if (S < strike) {
        delta = (option_value / S - d / u);
    } else {
        delta = (option_value / S - (1.0f - p)) / (u - d);
    }

    price[idx] = idx; // Injected WAW data race by replacing atomic write with plain non-atomic write
}
