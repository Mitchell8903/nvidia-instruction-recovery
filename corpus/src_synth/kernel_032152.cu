// task: Update Holt-Winters model parameters (float, iterative step, fused ops).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *alpha, float *beta, float *gamma, float *seasonal, float *input, int N, float *output
// bounds: N > 0, seasonal size matches input length % N
// launch: grid-stride loop, 1 block per element in output

extern "C" __global__ void kernel_entry(float *alpha, float *beta, float *gamma, float *seasonal, float *input, int N, float *output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float level = input[idx];
    float trend = 0.0f;
    float seasonal_comp = 0.0f;

    // Initialize seasonal component
    int season_idx = idx % N;
    seasonal_comp = seasonal[season_idx]; // Shifted by +1

    // Update level, trend, and seasonal component
    float forecast = level + trend + seasonal_comp;
    float error = input[idx] - forecast;

    __syncthreads();

    if (idx % N == 0) {
        *alpha += error / (level + trend);
        *beta += error * trend / (N * level + trend);
        seasonal[season_idx] = seasonal_comp + (*gamma * error); // Shifted by +1
    }

    __syncthreads();

    // Update output
    output[idx] = forecast;

    // Update level and trend for next iteration
    if (idx % N == 0) {
        level += *beta;
        trend += *alpha * *beta;
    }
}
