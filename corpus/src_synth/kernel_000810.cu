// task: Direct 3D convolution, NCDHW, float32, global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input tensor, weights: convolutional filter, output: output tensor
// bounds: input is NCDHW, weights are KCDHW, output is NCDHW
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = 1, gridDim.z = 1
//         blockDim.x = number of samples to process per block

__device__ float convolutional_filter(const float* input, const float* weights, int N, int C, int D, int H, int W, int K, int Kh, int Kw, int sample, int filter) {
    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int in_idx = sample * C * D * H * W + filter * D * H * W + d * H * W + h * W + w;
                int wt_idx = filter * C * Kh * Kw + C * Kh * Kw + d * Kh * Kw + h * Kw + w; // Changed to shift by +1
                sum += input[in_idx] * weights[wt_idx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* input, const float* weights, float* output, int N, int C, int D, int H, int W, int K, int Kh, int Kw) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= N) return;

    for (int filter = 0; filter < K; ++filter) {
        output[sample * K + filter] = convolutional_filter(input, weights, N, C, D, H, W, K, Kh, Kw, sample, filter);
    }
}
