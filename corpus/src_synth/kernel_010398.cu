// task: FDM explicit scheme for a batch of options with common parameters (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   price[] - input option prices [batch_size], strike_price - float, time_step - float, risk_free_rate - float, dividend_yield - float, volatility - float, grid_size - int, batch_size - int
// bounds: batch_size > 0, grid_size > 0
// launch: (blockDim.x * blockIdx.x + threadIdx.x) < batch_size
extern "C" __global__ void kernel_entry(float* price, float strike_price, float time_step, float risk_free_rate, float dividend_yield, float volatility, int grid_size, int batch_size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= batch_size) return;

    float S = price[idx]; // current stock price
    float dt = time_step;
    float r = risk_free_rate;
    float q = dividend_yield;
    float sigma = volatility;
    float d1, d2, A1, A2, exp_term;
    float up = S * exp(sigma * sqrt(dt));
    float down = S * exp(-sigma * sqrt(dt));
    float pu = 0.5f;
    float pd = 0.5f;

    float u = exp((r - q) * dt + sigma * sqrt(dt));
    float d = exp((r - q) * dt - sigma * sqrt(dt));
    float p_u = (exp(r * dt) - d) / (u - d);
    float p_d = 1.0f - p_u;

    __shared__ float V[512];
    int shared_idx = threadIdx.x;
    V[shared_idx] = S;
    __syncthreads();

    for (int j = 1; j < grid_size; ++j) {
        int next_shared_idx = shared_idx + 1;
        if (next_shared_idx >= blockDim.x) break;

        float next_price = u * V[shared_idx] - d * V[next_shared_idx];
        __syncthreads();
        V[next_shared_idx] = max(0.0f, next_price - strike_price);
    }

    for (int j = grid_size - 2; j >= 0; --j) {
        int shared_idx = threadIdx.x;
        if (shared_idx < blockDim.x - 1) {
            float V_next = p_u * V[shared_idx + 1] + p_d * V[shared_idx];
            V[shared_idx] = max(0.0f, S * exp((r - q) * dt * j) - strike_price);
        }
        __syncthreads();
    }

    price[idx] = S * exp((r - q) * dt * grid_size) * V[shared_idx];
}
