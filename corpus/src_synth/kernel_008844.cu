// task: Alpha blending (src_alpha over dst, half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, src_alpha: source alpha value (0-255)
// bounds: 0 <= x < width, 0 <= y < height, 0 <= src[src_idx] <= 255, 0 <= dst[dst_idx] <= 255
// launch: grid-stride loop over image pixels

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(char* src, char* dst, int width, int height, int src_alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int src_idx = y * width + x;
    const int dst_idx = src_idx; // Assuming src and dst are in the same layout

    const float src_val = static_cast<float>(src[src_idx]) / 255.0f;
    const float alpha = static_cast<float>(src_alpha) / 255.0f;

    const float blended_val = (src_val * alpha + dst[dst_idx] * (1.0f - alpha)) / 0.5f;

    // Inject WAW data race by removing atomic operation and thread guard
    dst[dst_idx] = static_cast<char>(clamp(blended_val * 255.0f, 0.0f, 255.0f));
}
