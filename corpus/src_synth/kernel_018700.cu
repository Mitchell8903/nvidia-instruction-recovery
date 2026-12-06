// task: Upsample binary mask using bilinear interpolation (double resolution)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_mask - input binary mask [char], dst_mask - output upsampled mask [char]
// bounds: src_mask width and height are powers of 2, dst_mask width is twice src_mask width, dst_mask height is twice src_mask height
// launch: gridDim.x = (dst_width + 15) / 16, blockDim.x = 16; gridDim.y = (dst_height + 15) / 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(char* src_mask, char* dst_mask, int src_width, int src_height, int dst_width, int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dst_width || y >= dst_height) return;

    const float u = static_cast<float>(x) / (dst_width - 1);
    const float v = static_cast<float>(y) / (dst_height - 1);

    const int x0 = static_cast<int>(u * (src_width - 1));
    const int y0 = static_cast<int>(v * (src_height - 1));

    const int x1 = min(x0 + 1, src_width - 1);
    const int y1 = min(y0 + 1, src_height - 1);

    const char* src_mask_ptr = &src_mask[y0 * src_width + x0];
    const char* src_mask_next_row = &src_mask[(y0 + 1) * src_width + x0];

    const float p00 = src_mask_ptr[0];
    const float p01 = src_mask_ptr[1];
    const float p10 = src_mask_next_row[0];
    const float p11 = src_mask_next_row[1];

    const float u_diff = u * (src_width - 1) - x0;
    const float v_diff = v * (src_height - 1) - y0;

    if (threadIdx.x < 8) {
        __syncthreads();
    }

    const char interpolated_value = static_cast<char>(p00 + (p01 - p00) * u_diff + (p10 - p00) * v_diff + (p11 - p00 - (p10 - p00) - (p01 - p00)) * u_diff * v_diff);

    dst_mask[y * dst_width + x] = interpolated_value;
}
