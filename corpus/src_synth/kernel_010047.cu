// task: Calculate basket put option payoff (double) for N assets, dynamic weights.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   payoffs[N] - array of option payoff for each asset (double)
// bounds: N > 0, payoffs is valid for indices [0...N-1]
// launch: threadsPerBlock <= N, gridDim.x * blockDim.x >= N

__device__ double calculate_payoff(double strike_price, double spot_price) {
    return max(0.0, strike_price - spot_price);
}

extern "C" __global__ void kernel_entry(double* payoffs, int N, double* weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double weighted_payoff = 0.0;
        for (long long i = 0; i <= N; ++i) { // Out-of-bounds write here
            weighted_payoff += calculate_payoff(1.0, payoffs[i]) * weights[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            payoffs[idx] = weighted_payoff;
        }
    }
}
