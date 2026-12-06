// task: Compute multi-scale Shi-Tomasi score (float32, N scales, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input image data (N images, C channels, HxW pixels)
// bounds: 0 <= c < C, 0 <= h < H, 0 <= w < W, 0 <= scale < N
// launch: (C*H*W*N) threads per block

__device__ float computeGradientMagnitude(float const *input, int C, int H, int W, int c, int h, int w, int scale) {
    const int idx = c * H * W + h * W + w;
    const float dx = input[idx + 1] - input[idx - 1];
    const float dy = input[idx + W] - input[idx - W];
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(float const *d_in, float *d_out, int C, int H, int W, int N) {
    const int c = blockIdx.x / (H * W * N);
    const int h = (blockIdx.x / (W * N)) % H;
    const int w = blockIdx.x / N % W;
    const int scale = blockIdx.x % N;

    if (c < C && h < H && w < W && scale < N) {
        float gx = computeGradientMagnitude(d_in, C, H, W, c, h, w, scale);
        float gy = computeGradientMagnitude(d_in, C, H, W, c, h, w, scale);
        __syncthreads(); // Remove this line
        d_out[scale * C * H * W + c * H * W + h * W + w] = gx * gx + gy * gy;
    }
}
