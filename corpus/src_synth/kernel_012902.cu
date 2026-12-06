// task: Transposed 2D Convolution (deconv, NCHW, K spatial 3x3, stride 2, pad 1) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dot_product(const float* a, const float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(
    const float* input, float* output,
    int N, int C, int H, int W,
    const float* filter,
    int K, int FH, int FW
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            float sum = 0.0f;
            for (int fh = 0; fh < FH; ++fh) {
                for (int fw = 0; fw < FW; ++fw) {
                    int h_out = (threadIdx.y * 2 - FH + fh);
                    int w_out = (threadIdx.z * 2 - FW + fw);

                    if (h_out >= 0 && h_out < H && w_out >= 0 && w_out < W) {
                        sum += dot_product(
                            &input[n * C * H * W + c * H * W + h_out * W + w_out],
                            &filter[k * C * FH * FW + c * FH * FW + fh * FW + fw],
                            1
                        );
                    }
                }
            }
            if (threadIdx.x < K) { __syncthreads(); } // Introduce barrier divergence
            output[n * K * H * W + k * H * W + threadIdx.y * 2 * W + threadIdx.z * 2] = sum;
        }
    }
}
