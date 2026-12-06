// task: Conv2D (NCHW) to Conv2D (NHWC) output conversion within kernel, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void convert(int in_idx, int out_idx, const float* input, float* output, int N, int C, int H, int W) {
    if (in_idx >= N * C * H * W || out_idx >= N * C * H * W) return;
    output[out_idx] = input[in_idx];
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N, int C, int H, int W) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h = blockIdx.z * blockDim.z + threadIdx.z;

    if (n < N && c < C && h < H) {
        for (int w = 0; w <= W; ++w) { // Shift index by +1
            int in_idx = n * C * H * W + c * H * W + h * W + w;
            int out_idx = n * C * H * W + c * W * H + h * W + w;
            convert(in_idx, out_idx, input, output, N, C, H, W);
        }
    }
}
