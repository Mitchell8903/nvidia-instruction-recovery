// task: Sub-pixel accurate bicubic 2D image interpolation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: src width in pixels, height: src height in pixels, dst_width: destination width in pixels, dst_height: destination height in pixels
// bounds: src is at least width*height floats, dst is at least dst_width*dst_height floats
// launch: grid=(dst_width+31)/32, block=32

extern "C" __global__ void kernel_entry(float* src, int width, int height, float* dst, int dst_width, int dst_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dst_width || y >= dst_height) return;

    const float x_f = static_cast<float>(x);
    const float y_f = static_cast<float>(y);

    const float sx = width - 1.0f;
    const float sy = height - 1.0f;

    const int ix = static_cast<int>(x_f);
    const int iy = static_cast<int>(y_f);

    const float fx = x_f - ix;
    const float fy = y_f - iy;

    const float wx[4] = {
        (-1.5f * fx + 2.0f) * fx * fx - 0.5f * fx,
        (2.5f * fx - 4.0f) * fx * fx + 1.5f * fx,
        (-0.5f * fx + 1.0f) * fx * fx + 0.5f * fx,
        fx * fx * fx
    };

    const float wy[4] = {
        (-1.5f * fy + 2.0f) * fy * fy - 0.5f * fy,
        (2.5f * fy - 4.0f) * fy * fy + 1.5f * fy,
        (-0.5f * fy + 1.0f) * fy * fy + 0.5f * fy,
        fy * fy * fy
    };

    float value = 0.0f;

    for (int cy = -1; cy <= 2; ++cy) {
        const int iy_clip = iy + cy;
        if (iy_clip < 0 || iy_clip >= height) continue;

        for (int cx = -1; cx <= 2; ++cx) {
            const int ix_clip = ix + cx;
            if (ix_clip < 0 || ix_clip >= width) continue;

            __syncthreads(); // Remove this to introduce the race
            const float* src_ptr = &src[iy_clip * width + ix_clip];
            value += wx[cx] * wy[cy] * *src_ptr;
        }
    }

    dst[y * dst_width + x] = value;
}
