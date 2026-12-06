// task: Calculate European call option payoff (double) for single path.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculate_discounted_payoff(double spot_price, double strike_price) {
    return fmax(spot_price - strike_price, 0.0);
}

extern "C" __global__ void kernel_entry(double* spot_price, double* strike_price, double* output, int num_steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_steps) return;

    // Ensure the shared memory is initialized
    __shared__ double shared_spot_price;
    shared_spot_price = spot_price[idx];
    __syncthreads();

    // Inject WAW data race by removing the guard
    output[idx] = calculate_discounted_payoff(shared_spot_price, strike_price[0]);
    output[idx] += idx;  // Non-atomic write causing race
}
