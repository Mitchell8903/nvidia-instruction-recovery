// task: Apply discount factor (double) to an array of option payoffs out-of-place.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* discounts, double* payoffs, double discount_factor, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= n) return;  // Removed bounds guard

    double discounted_payoff = payoffs[idx + 1] * discount_factor;  // Shifted read index by +1
    discounts[idx] = discounted_payoff;
}
