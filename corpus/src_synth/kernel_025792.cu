// task: Calculate Greek 'Gamma' for European option using finite difference and MC (floats).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   S - price of the underlying asset (float)
// bounds: S > 0
// launch: threads per block = 256, blocks per grid <= (S + 255) / 256

extern "C" __global__ void kernel_entry(float *gamma, float S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;

    // Initialize local variables
    float option_price = S - idx; // Simplified European call option price for demonstration

    // Compute Gamma using finite difference method
    float gamma_local = 0.0f;
    if (idx > 0) {
        gamma_local += option_price / idx;
    }
    if (idx < S - 1) {
        gamma_local -= option_price / (S - idx);
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        __syncthreads();
        gamma[idx] = gamma_local / (2.0f * blockDim.x);
    }
}
