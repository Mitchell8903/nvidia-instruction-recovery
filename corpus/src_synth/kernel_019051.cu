// task: Generate flow field pyramid level (float, from previous level, scale then bilinear upsample)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prevFlow: input flow field (N x H x W x 2), destFlow: output flow field (N x H_out x W_out x 2), scale: scaling factor, N: number of images, H: height, W: width
// bounds: prevFlow has dimensions [N][H][W][2], destFlow is uninitialized, scale > 1.0, N > 0, H > 0, W > 0
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = ((H_out + blockDim.y - 1) / blockDim.y), gridDim.z = ((W_out + blockDim.z - 1) / blockDim.z)
extern "C" __global__ void kernel_entry(float* prevFlow, float* destFlow, float scale, int N, int H, int W) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    const int w = blockIdx.z * blockDim.z + threadIdx.z;

    const int H_out = H * scale;
    const int W_out = W * scale;

    if (n >= N || h >= H_out || w >= W_out) {
        return;
    }

    const float x = (w / static_cast<float>(W_out - 1)) * (W - 1);
    const float y = (h / static_cast<float>(H_out - 1)) * (H - 1);

    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = min(x0 + 1, W - 1);
    const int y1 = min(y0 + 1, H - 1);

    const float tx = x - x0;
    const float ty = y - y0;

    // Injected non-atomic write causing WAW race
    destFlow[n * H_out * W_out * 2 + h * W_out * 2 + w * 2] = (1.0f - tx) * prevFlow[n * H * W * 2 + y0 * W * 2 + x0 * 2] +
                                                           tx * prevFlow[n * H * W * 2 + y1 * W * 2 + x0 * 2];
    destFlow[n * H_out * W_out * 2 + h * W_out * 2 + w * 2 + 1] = (1.0f - ty) * prevFlow[n * H * W * 2 + y0 * W * 2 + x0 * 2 + 1] +
                                                                 tx * prevFlow[n * H * W * 2 + y1 * W * 2 + x0 * 2 + 1];
}
