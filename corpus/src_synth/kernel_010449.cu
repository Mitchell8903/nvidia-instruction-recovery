// task: Calculate discounted payoff value (Payoff * exp(-rT)) for a batch of options (float).
// injection_type: divergent_thread

// args:   Payoff - float array containing the payoffs, r - discount rate per time period, T - total time periods, numOptions - number of options in the batch
// bounds: numOptions > 0
// launch: grid-stride loop over all options

#include <cuda_runtime.h>

__device__ __forceinline__ float exp_f32(float x) {
    return expf(x);
}

extern "C" __global__ void kernel_entry(float* Payoff, float r, float T, int numOptions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numOptions) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        float discountFactor = exp_f32(-r * T);
        Payoff[idx] *= discountFactor;
    }
}
