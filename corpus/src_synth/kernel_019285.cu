// task: Disparity map smoothing with WLS filter (float, full image)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input disparity map), dst (output smoothed disparity map), wls_lambda (smoothing parameter)
// bounds: src and dst have same dimensions, non-negative disparities
// launch: 1D block with blockDim.x elements, gridDim.x blocks

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const float wls_lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = gridDim.x * blockDim.x;

    if (idx >= width) return;

    float disparity = src[idx];
    float sum_weights = 0.0f;
    float sum_products = 0.0f;

    for (int offset = -1; offset <= 1; ++offset) {
        int neighbor_idx = idx + offset;
        if (neighbor_idx >= 0 && neighbor_idx < width) {
            float neighbor_disparity = src[neighbor_idx];
            float weight = exp(-(disparity - neighbor_disparity) * (disparity - neighbor_disparity) / (2.0f * wls_lambda));
            sum_weights += weight;
            sum_products += weight * neighbor_disparity;
        }
    }

    dst[idx] = sum_weights > 0.0f ? sum_products / sum_weights : disparity;
}
