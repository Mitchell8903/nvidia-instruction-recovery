// task: Batch Normalization backward pass (gradient calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   g_output_grads: gradient of the output, g_input_data: input data, g_weights: weights, g_biases: biases
// bounds: N: number of samples, C: number of channels, H: height, W: width
// launch: gridDim.x = (N + 255) / 256, blockDim.x = 256

__device__ float batch_norm_grad(float output_grad, float input_data, float mean, float var_inv) {
    return output_grad * var_inv * (input_data - mean);
}

extern "C" __global__ void kernel_entry(
    float* g_output_grads,
    const float* g_input_data,
    const float* g_weights,
    const float* g_biases,
    float* g_input_grads,
    float* g_weight_grads,
    float* g_bias_grads,
    int N, int C, int H, int W) {

    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N * C * H * W) return;

    const int c = n / (H * W);
    const int h = (n % (H * W)) / W;
    const int w = n % W;

    float mean = 0.0f;
    float var = 0.0f;
    // Assume these values are precomputed and passed to the kernel
    __shared__ float smean, svar;

    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            mean += g_input_data[c * H * W + i * W + j];
            var += g_input_data[c * H * W + i * W + j] * g_input_data[c * H * W + i * W + j];
        }
    }

    __syncthreads();

    smean = mean;
    svar = var;

    if (threadIdx.x == 0) {
        mean /= (float)(H * W);
        var /= (float)(H * W) - 1.0f; // Bessel's correction
    }

    __syncthreads();

    float var_inv = 1.0f / sqrt(var + 1e-5f);

    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            g_input_grads[c * H * W + i * W + j] = batch_norm_grad(g_output_grads[c * H * W + i * W + j], g_input_data[c * H * W + i * W + j], mean, var_inv);
        }
    }

    __syncthreads();

    float sum_weights = 0.0f;
    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            sum_weights += g_output_grads[c * H * W + i * W + j] * (g_input_data[c * H * W + i * W + j] - mean);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        *g_weight_grads += sum_weights / (float)(H * W);
        for (int k = 1; k < C; ++k) {
            g_weight_grads[k] = 0.0f;
        }
    }

    __syncthreads();

    float sum_biases = 0.0f;
    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            sum_biases += g_output_grads[c * H * W + i * W + j];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        *g_bias_grads += sum_biases / (float)(H * W);
    }
}
