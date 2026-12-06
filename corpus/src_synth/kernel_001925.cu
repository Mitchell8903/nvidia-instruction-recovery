// task: Compute gradients for LayerNorm gamma (scale) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input tensor of shape [N, H], y: output tensor of shape [N, H], g: gradient tensor of shape [N, H], gamma: scale parameter tensor of shape [H], beta: shift parameter tensor of shape [H]
// bounds: N > 0, H > 0
// launch: grid-stride loop over all elements in x, y, and g

__device__ float mean(const float* arr, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += arr[i];
    }
    return sum / static_cast<float>(n);
}

__device__ float var(const float* arr, int n, float mean) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += (arr[i] - mean) * (arr[i] - mean);
    }
    return sum / static_cast<float>(n);
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* g, float* gamma, int N, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * H) {
        int n_idx = idx / H; // batch index
        int h_idx = idx % H; // hidden index

        // Compute mean and variance of x[n_idx]
        float mean_x_n = mean(&x[n_idx * H], H);
        float var_x_n = var(&x[n_idx * H], H, mean_x_n);

        // Compute the gradient for gamma
        float grad_gamma_h = 0.0f;
        for (int i = 0; i < N; ++i) {
            grad_gamma_h += g[i * H + h_idx] * (y[i * H + h_idx] - mean_x_n) / sqrt(var_x_n + 1e-6);
        }

        // Atomic add to gamma[h_idx]
        atomicAdd(&gamma[h_idx], grad_gamma_h);

        // Out-of-bounds write
        if (h_idx == H) {
            gamma[H] = 0.0f; // Write into the element one past the allocated range
        }
    }
}
