// task: Upsample feature maps using bilinear interpolation (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputFeatureMaps: input feature maps, float type, 4D tensor (N, C, H, W)
// bounds: N > 0, C > 0, H > 0, W > 0, grid.x == C, grid.y * blockDim.y <= H, grid.z * blockDim.z <= W
// launch: gridDim = (C, ceil(H / blockDim.y), ceil(W / blockDim.z)), blockDim = (1, blockDim.y, blockDim.z)

extern "C" __global__ void kernel_entry(const float* inputFeatureMaps, float* outputFeatureMaps,
                                      int N, int C, int H, int W, int outH, int outW) {
    const int n = blockIdx.x / gridDim.y + blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x % gridDim.y;
    if (n >= N || c >= C) return;

    const float hRatio = static_cast<float>(H - 1) / (outH - 1);
    const float wRatio = static_cast<float>(W - 1) / (outW - 1);

    for (int outY = blockIdx.y * blockDim.y + threadIdx.y; outY < outH; outY += blockDim.y) {
        if (outY >= H) break;

        const float y = static_cast<float>(outY) * hRatio;
        int row1 = static_cast<int>(y);
        int row2 = min(row1 + 1, H - 1);
        float weight1 = 1.0f - (y - row1);

        for (int outX = blockIdx.z * blockDim.z + threadIdx.z; outX < outW; outX += blockDim.z) {
            if (outX >= W) break;

            const float x = static_cast<float>(outX) * wRatio;
            int col1 = static_cast<int>(x);
            int col2 = min(col1 + 1, W - 1);
            float weight2 = 1.0f - (x - col1);

            outputFeatureMaps[n * C * outH * outW + c * outH * outW + outY * outW + outX] =
                inputFeatureMaps[n * C * H * W + c * H * W + row1 * W + col1] * weight2 * weight1 +
                inputFeatureMaps[n * C * H * W + c * H * W + row1 * W + col2] * weight2 * (1.0f - weight1) +
                inputFeatureMaps[n * C * H * W + c * H * W + row2 * W + col1] * (1.0f - weight2) * weight1 +
                inputFeatureMaps[n * C * H * W + c * H * W + row2 * W + col2 + 1]; // Out-of-bounds read
        }
    }
}
