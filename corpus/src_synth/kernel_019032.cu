// task: Nearest neighbor image interpolation (uint8, single channel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_img: input image data, dst_img: output image data, src_w: width of source image, src_h: height of source image, dst_w: width of destination image, dst_h: height of destination image
// bounds: src_img is at least src_w * src_h * sizeof(char), dst_img is at least dst_w * dst_h * sizeof(char)
// launch: gridDim.x * blockDim.x >= dst_w, gridDim.y * blockDim.y >= dst_h

extern "C" __global__ void kernel_entry(const char* src_img, char* dst_img, int src_w, int src_h, int dst_w, int dst_h) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_w || dst_y >= dst_h) return;

    const float src_scale_x = static_cast<float>(src_w - 1) / (dst_w - 1);
    const float src_scale_y = static_cast<float>(src_h - 1) / (dst_h - 1);

    const float src_x = dst_x * src_scale_x;
    const float src_y = dst_y * src_scale_y;

    const int src_x_floor = static_cast<int>(floorf(src_x));
    const int src_x_ceil = min(src_w - 1, static_cast<int>(ceilf(src_x)));
    const int src_y_floor = static_cast<int>(floorf(src_y));
    const int src_y_ceil = min(src_h - 1, static_cast<int>(ceilf(src_y)));

    float weight_x = src_x - src_x_floor;
    float weight_y = src_y - src_y_floor;

    char value = static_cast<char>(
        (1.0f - weight_x) * ((1.0f - weight_y) * src_img[src_y_floor * src_w + src_x_floor] +
                             weight_y * src_img[(src_y_ceil * src_w + src_x_floor)]) +
        weight_x * ((1.0f - weight_y) * src_img[src_y_floor * src_w + src_x_ceil] +
                     weight_y * src_img[(src_y_ceil * src_w + src_x_ceil)])
    );

    // Removed __syncthreads()
    dst_img[dst_y * dst_w + dst_x] = value;
}
