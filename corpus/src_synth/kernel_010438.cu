// task: Log-Normal Probability Density Function (PDF) calculation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float mu, float sigma, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = input[idx];
    float pdf = 1.0f / (x * sigma * sqrt(2.0f * M_PI)) * exp(-0.5f * pow((log(x) - mu) / sigma, 2.0f));
    output[idx] = pdf; // Removed __syncthreads()
}
