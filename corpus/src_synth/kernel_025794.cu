// task: Price exotic option with custom payoff function using MC, global memory state (doubles).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nSamples - number of Monte Carlo samples, seed - random seed for initialization
// bounds: nSamples > 0, seed >= 0
// launch: one thread per sample

extern "C" __global__ void kernel_entry(long long nSamples, double *d_rnd, double *d_prices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nSamples) { // Introduce out-of-bounds write by changing '<' to '<='
        // Initialize random number generator
        unsigned long long seed = static_cast<unsigned long long>(seed) + idx * 123456789ULL;
        double randU = __umulhi(seed, 0xdeadbeefULL) * 5.421010862427522e-20;

        // Simulate stock price path (simple Geometric Brownian Motion)
        double S = 100.0;
        for (int t = 1; t <= 252; ++t) {
            double randZ = __umulhi(seed, 0xdeadbeefULL) * 5.421010862427522e-20;
            S += 0.01 * S * randZ * sqrt(1.0 / 252.0);
        }

        // Apply custom payoff function (e.g., European call option)
        double payoff = max(S - 100.0, 0.0);

        // Store the result in global memory
        d_prices[idx + 1] = payoff; // Introduce out-of-bounds write by shifting index by +1
    }
}
