// task: Direct 2D convolution, NCHW, double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input tensor of shape (N, C, H, W), filter: filter tensor of shape (K, C, kH, kW), output: output tensor of shape (N, K, outH, outW)
// bounds: N > 0, C > 0, H >= kH, W >= kW, K > 0
// launch: gridDim.x = ceil(N / blockDim.x), gridDim.y = ceil(K / blockDim.y), blockDim.x = min(N, BLOCK_SIZE_X), blockDim.y = min(K, BLOCK_SIZE_Y)

#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 8

__device__ double dotProduct(double* a, double* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* input, double* filter, double* output, int N, int C, int H, int W, int K, int kH, int kW, int strideH, int strideW) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= K) return;

    int outH = (H - kH + strideH) / strideH;
    int outW = (W - kW + strideW) / strideW;

    for (int c = 0; c < C; ++c) {
        double* inputPtr = &input[n * C * H * W + c * H * W];
        double* filterPtr = &filter[k * C * kH * kW + c * kH * kW];
        double* outputPtr = &output[n * K * outH * outW + k * outH * outW];

        for (int h = 0; h < outH; ++h) {
            for (int w = 0; w < outW; ++w) {
                int iH = h * strideH;
                int iW = w * strideW;

                double* inputSubPtr = &inputPtr[iH * W + iW];
                double* filterSubPtr = &filterPtr[0];

                outputPtr[h * outW + w] += dotProduct(inputSubPtr, filterSubPtr, kH * kW);
            }
        }
    }
}
