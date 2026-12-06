// task: Resize image to specific dimensions using bilinear interpolation `float` out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_img (input image data), src_w (width of input image), src_h (height of input image),
//         dst_img (output image data), dst_w (width of output image), dst_h (height of output image)
// bounds: src_img must be at least src_w * src_h * 4 bytes, dst_img must be at least dst_w * dst_h * 4 bytes
// launch: block.x * grid.x = src_w, block.y * grid.y = src_h

extern "C" __global__ void kernel_entry(float* src_img, int src_w, int src_h, float* dst_img, int dst_w, int dst_h) {
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_w || dst_y >= dst_h) return;

    float u = static_cast<float>(dst_x) / (dst_w - 1);
    float v = static_cast<float>(dst_y) / (dst_h - 1);

    int src_x0 = static_cast<int>(u * (src_w - 1));
    int src_y0 = static_cast<int>(v * (src_h - 1));
    int src_x1 = min(src_x0 + 1, src_w - 1);
    int src_y1 = min(src_y0 + 1, src_h - 1);

    float u_f = u * (src_w - 1) - src_x0;
    float v_f = v * (src_h - 1) - src_y0;

    for (int c = 0; c < 4; ++c) {
        dst_img[dst_y * dst_w * 4 + dst_x * 4 + c] =
            src_img[src_y0 * src_w * 4 + src_x0 * 4 + c] * (1 - u_f) * (1 - v_f) +
            src_img[src_y0 * src_w * 4 + src_x1 * 4 + c] * u_f * (1 - v_f) +
            src_img[src_y1 * src_w * 4 + src_x0 * 4 + c] * (1 - u_f) * v_f +
            src_img[src_y1 * src_w * 4 + src_x1 * 4 + c] * u_f * v_f;
    }
}
