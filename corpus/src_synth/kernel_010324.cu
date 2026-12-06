// task: Fused GBM path generation and Asian call payoff calculation (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* S, float* T, float* K, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float spot = S[idx];
    float time = T[idx];
    float strike = K[idx];

    // Example Asian call payoff calculation
    float average = 0.0f;
    for (int i = 0; i < time; ++i) {
        average += spot * exp(-time * i);
    }
    average /= time;

    result[idx] = max(average - strike, 0.0f);
}
