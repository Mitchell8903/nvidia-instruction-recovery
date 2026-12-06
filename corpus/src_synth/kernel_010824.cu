// task: Price American option using Longstaff-Schwarz (float, continuation value per path, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spot_price: float - current stock price
// bounds: spot_price > 0
// launch: [num_paths] x [num_timesteps]
extern "C" __global__ void kernel_entry(const float* spot_price, const float* strike_price, 
                                       const float* risk_free_rate, const float* dividend_yield, 
                                       const float* volatility, const int* num_steps, 
                                       const float* continuation_values, float* option_prices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_values[256];
    int tid = threadIdx.x;

    // Load data into shared memory
    shared_values[tid] = continuation_values[idx];
    __syncthreads();

    float current_price = spot_price[idx];
    for (int t = num_steps[idx] - 1; t >= 0; --t) {
        if (tid < 256 && tid + blockDim.x * blockIdx.x <= gridDim.x * blockDim.x) { // Injection here: change "<" to "<="
            float next_price = shared_values[tid + blockDim.x * blockIdx.x];
            if (next_price < strike_price[idx]) {
                float exercise_value = next_price - strike_price[idx];
                float continuation_value = risk_free_rate[idx] * (exercise_value + next_price);
                shared_values[tid] = max(exercise_value, continuation_value);
            } else {
                shared_values[tid] = next_price;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        option_prices[idx] = shared_values[0];
    }
}
