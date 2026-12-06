// task: MC simulation for European put using control variates (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_prices,
    float* d_payoffs,
    int N,
    float discount_rate
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Bounds check for shared memory access
    __shared__ float s_price;
    s_price = 0.0f;
    __syncthreads();

    // Control variate approach
    if (idx < N) {
        s_price += d_prices[idx];
    }
    __syncthreads();

    // Calculate payoff with control variates
    if (idx < N) {
        float price_with_cv = d_prices[idx] - 0.5f * s_price / N;
        d_payoffs[idx] = fmaxf(0.0f, discount_rate * price_with_cv);
    }

    // Introduce out-of-bounds write
    if (idx < N) {
        d_payoffs[idx + 1] = 0.0f;  // Write into the element one past the allocated range
    }
}
