// task: Dilated 2D Convolution (direct, NCHW, K spatial 3x3, dilation 2) for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,     // [in] NCHW
    const float* filters,  // [in] KCCW
    float* output,        // [out] NCOH
    int N,                // Number of images
    int C,                // Number of input channels
    int H,                // Height of input images
    int W                 // Width of input images
) {
    const int K = 1;  // Kernel size is fixed to 3x3
    const int Dilation = 2;

    // Indices for NCHW and KCCW
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    const int o = blockIdx.z * blockDim.z + threadIdx.z;

    if (n >= N || c >= C || o >= H) return;  // Bounds check

    // Output indices
    const int oh = o / (W * K);
    const int ow = (o % (W * K)) / K;
    const int kw = o % K;
    const int kh = (o - oh * W * K - ow * K) / K;

    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            // Dilated indices
            int ih = oh * Dilation + kh - i;
            int iw = ow * Dilation + kw - j;

            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                const int ic = c % C;  // Input channel index
                sum += input[n * C * H * W + ic * H * W + ih * W + iw] *
                       filters[o * K * K + i * K + j];
            }
        }
    }

    output[n * C * H * W + o] = sum;  // Race condition: read without synchronization
}
