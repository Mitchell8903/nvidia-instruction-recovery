// task: Direct 2D convolution, 3x3 kernel, stride 1, half, NCHW
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data, float* - size [N * C * H * W]
// bounds: N > 0, C > 0, H >= 3, W >= 3
// launch: gridDim.x = (W + 2) / 3, gridDim.y = (H + 2) / 3, blockDim.x = 3, blockDim.y = 3
extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    const int n = blockIdx.y * gridDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N || c >= C) return;

    const int h_start = n * C * H * W + c * H * W;
    float sum[9];

    for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) {
            const int h_index = h_start + ((threadIdx.y + k) * W + (threadIdx.x + l)) * C;
            sum[k * 3 + l] = input[h_index];
        }
    }

    __syncthreads(); // Missing __syncthreads() here

    output[n * C * H * W + c * H * W] = sum[0] + sum[1] + sum[2] +
                                        sum[3] + sum[4] + sum[5] +
                                        sum[6] + sum[7] + sum[8];
}
