// task: Calculate lookback put option payoff (float) using minimum price along path.
// injection_type: safe

#include <cuda_runtime.h>

// args:   S - stock prices at each time step (float pointer, size is gridDim.x * blockDim.x)
// bounds: S is always a 1D array of length gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x >= number_of_prices_in_path

extern "C" __global__ void kernel_entry(float* S) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float min_price = S[idx];
    for (long long i = idx - blockDim.x; i >= 0 && i < idx; i -= blockDim.x) {
        min_price = fmin(min_price, S[i]);
    }
    __syncthreads();

    float payoff = max(0.0f, min_price - 100.0f);
    S[idx] = payoff;
}
