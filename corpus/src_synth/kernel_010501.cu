// task: Calculate payoff for a Spread Option (Call on S1-S2) using MC (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   num_paths: number of Monte Carlo paths
// bounds: num_paths > 0
// launch: grid stride loop, full block occupancy

extern "C" __global__ void kernel_entry(int* payoffs, float* S1, float* S2, int num_paths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;

    float payoff = max(0.0f, S1[idx] - S2[idx]);
    payoffs[idx] = payoff;
}
