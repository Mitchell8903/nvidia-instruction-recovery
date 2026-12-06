// task: Fused element-wise addition and Layer Normalization for float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* gamma, const float* beta, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += input[i];
    }
    __syncthreads();

    float mean = sum / static_cast<float>(N);
    float var = 0.0f;
    for (int i = 0; i < N; ++i) {
        var += (input[i] - mean) * (input[i] - mean);
    }
    __syncthreads();

    float inv_stddev = 1.0f / sqrt(var + 1e-5f);
    for (int i = 0; i < N; ++i) {
        output[i] = gamma[i] * (input[i] - mean) * inv_stddev + beta[i];
    }
}
