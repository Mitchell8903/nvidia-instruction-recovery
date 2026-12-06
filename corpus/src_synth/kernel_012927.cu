// task: Bilinear interpolation for 2D image upsampling (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w_src: width of input image, h_src: height of input image, w_dst: width of output image, h_dst: height of output image
// bounds: 0 <= x < w_dst, 0 <= y < h_dst
// launch: (w_dst + 31) / 32 * (h_dst + 31) / 32
extern "C" __global__ void kernel_entry(float* src, float* dst, int w_src, int h_src, int w_dst, int h_dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w_dst || y >= h_dst) return;

    const float u = static_cast<float>(x) / (w_dst - 1);
    const float v = static_cast<float>(y) / (h_dst - 1);

    const int x0 = static_cast<int>(u * (w_src - 1));
    const int y0 = static_cast<int>(v * (h_src - 1));
    const int x1 = min(x0 + 1, w_src - 1);
    const int y1 = min(y0 + 1, h_src - 1);

    const float u_f = u * (w_src - 1) - x0;
    const float v_f = v * (h_src - 1) - y0;

    // Remove __syncthreads() here
    dst[y * w_dst + x] = (
        src[y0 * w_src + x0] * (1.0f - u_f) * (1.0f - v_f) +
        src[y0 * w_src + x1] * u_f * (1.0f - v_f) +
        src[y1 * w_src + x0] * (1.0f - u_f) * v_f +
        src[y1 * w_src + x1] * u_f * v_f
    );
}
