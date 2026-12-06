// task: Calculate lookback put option payoff (double) using minimum price along path.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   spot_price: double - current stock price
//         strike_price: double - option strike price
//         min_price: double* - shared memory for min price along path
// bounds: spot_price and strike_price are non-negative
// launch: grid-stride loop, 1 thread per element
extern "C" __global__ void kernel_entry(double* spot_price, double* strike_price, double* result) {
    extern __shared__ double s_min[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x * gridDim.x;

    if (idx >= n) return;

    // Initialize shared memory
    s_min[threadIdx.x] = spot_price[idx];
    __syncthreads();

    // Compute min price along path using grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_min[threadIdx.x] = fmin(s_min[threadIdx.x], s_min[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Write min price to global memory - WAW data race
    result[idx] = strike_price[idx];  // Removed atomic operation and if condition
}
