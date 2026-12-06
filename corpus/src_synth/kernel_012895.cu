// task: 2D Convolution (direct, NCHW, K spatial 5x5, stride 1, pad 0) for float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input tensor (N, C, H, W), filter (K, C, 5, 5), output tensor (N, K, H, W)
// bounds: N>0, C>0, H>=5, W>=5, K>0
// launch: grid((H+4)/8, (W+4)/8, N*K), block(8, 8, 1)

__device__ float dot_product(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int N, int C, int H, int W, int K) {
    const int n = blockIdx.z * blockDim.y + threadIdx.y;
    const int k = blockIdx.x / (H / 8) * blockDim.y + threadIdx.y;
    const int h_base = blockIdx.x % (H / 8) * 8 + threadIdx.x;
    const int w_base = blockIdx.y * 8 + threadIdx.x;

    if (n >= N || k >= K || h_base >= H - 4 || w_base >= W - 4) return;

    __shared__ float shared_input[5][5];
    __syncthreads();

    for (int c = 0; c < C; ++c) {
        const int ih = h_base;
        const int iw = w_base;
        shared_input[ih - h_base + 2][iw - w_base + 2] = input[n * C * H * W + c * H * W + ih * W + iw];
    }
    __syncthreads();

    for (int o_h = 0; o_h < 8; ++o_h) {
        for (int o_w = 0; o_w < 8; ++o_w) {
            float sum = 0.0f;
            for (int c = 0; c < C; ++c) {
                sum += dot_product(&shared_input[o_h][o_w + 1], &filter[k * C * 5 * 5 + c * 5 * 5], 25); // Injected oob_read
            }
            output[n * K * H * W + k * H * W + (h_base + o_h) * W + (w_base + o_w)] = sum;
        }
    }
}
