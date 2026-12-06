// task: Calculate European Call option payoff (float, S-K)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   S: current stock price (float), K: strike price (float)
// bounds: none
// launch: grid stride loop over all values of S and K

extern "C" __global__ void kernel_entry(float* result, float S, float K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Ensure bounds are safe
    float local_S = S;
    float local_K = K;

    // Calculate payoff
    float payoff = max(local_S - local_K, 0.0f);
    result[idx] = payoff + 1.0f; // Out-of-bounds read by accessing result[idx + 1]
}
