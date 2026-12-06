// task: Per-channel image normalization (float, mean/stddev)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data (NCHW layout), N: number of images, C: number of channels, H: height, W: width
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= C

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* mean, const float* stddev, int N, int C, int H, int W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        int n = idx / (C * H * W);
        int c = (idx / (H * W)) % C;
        int h = (idx / W) % H;
        int w = idx % W;

        float value = input[idx];
        output[idx] = (value - mean[c]) / stddev[c]; // Removed atomicAdd, removed if condition
    }
}
