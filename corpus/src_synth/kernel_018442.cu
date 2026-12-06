// task: Scaled dot product attention normalization (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float softmax(float* logits, int idx, int n) {
    float max_logit = -1e9;
    for (int i = 0; i < n; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += exp(logits[i] - max_logit);
    }

    return exp(logits[idx] - max_logit) / sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int col = 0; col < k; ++col) {
        int idx = indices[row * k + col];
        if (idx >= 0 && idx < n) {
            output[row * k + col] = softmax(input, idx, n); // Removed __syncthreads()
        } else {
            output[row * k + col] = 0.0f;
        }
    }
}
