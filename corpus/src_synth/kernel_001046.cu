// task: Pointwise Conv2D + BN + ReLU, float32 (for depthwise separable).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input tensor of shape [C, H, W] in global memory.
// bounds: C > 0, H > 0, W > 0
// launch: gridDim.x = ceil(C / blockDim.x), blockDim.x = min(C, 256)
extern "C" __global__ void kernel_entry(const float* input, const float* weights, const float* bias, const float* scale, float* output) {
    const int C = gridDim.x * blockDim.x;
    const int H = blockIdx.y * blockDim.y + threadIdx.y;
    const int W = blockIdx.z * blockDim.z + threadIdx.z;

    if (H >= 256 || W >= 256) return; // Bounds check

    for (int c = C * blockIdx.x + threadIdx.x; c < C; c += blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int h = 0; h < 256; ++h) {
            for (int w = 0; w < 256; ++w) {
                int idx_in = c * 256 * 256 + h * 256 + w;
                int idx_w = c * 1 + 0 + 0; // Depthwise separable
                sum += input[idx_in] * weights[idx_w];
            }
        }
        output[c * 256 * 256 + H * 256 + W] = __fdividef(sum, scale[c]) + bias[c];
    }

    // Removed __syncthreads()
}
