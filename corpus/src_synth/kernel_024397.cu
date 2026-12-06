// task: Nearest neighbor 2D image interpolation for signed 16-bit fixed-point (s.15 format)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input 2D image, dst: output 2D image, width: input image width, height: input image height, new_width: output image width, new_height: output image height
// bounds: src must be at least width*height*2 bytes, dst must be at least new_width*new_height*2 bytes, all dimensions must be positive integers
// launch: gridDim.x * blockDim.x must be >= new_width, gridDim.y * blockDim.y must be >= new_height

extern "C" __global__ void kernel_entry(const short* src, short* dst, int width, int height, int new_width, int new_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= new_width || y >= new_height) return;

    const float fx = static_cast<float>(x) / (new_width - 1) * (width - 1);
    const float fy = static_cast<float>(y) / (new_height - 1) * (height - 1);

    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);

    const float tx = fx - x0;
    const float ty = fy - y0;

    __syncthreads(); // Added synchronization barrier

    const short v00 = src[y0 * width + x0];
    const short v01 = src[y0 * width + x1];
    const short v10 = src[y1 * width + x0];
    const short v11 = src[y1 * width + x1];

    const float v00f = static_cast<float>(v00) / 32768.0f;
    const float v01f = static_cast<float>(v01) / 32768.0f;
    const float v10f = static_cast<float>(v10) / 32768.0f;
    const float v11f = static_cast<float>(v11) / 32768.0f;

    __syncthreads(); // Added synchronization barrier

    const float interpolated_value_f = (1 - tx) * ((1 - ty) * v00f + ty * v10f) + tx * ((1 - ty) * v01f + ty * v11f);

    dst[y * new_width + x] = static_cast<short>(interpolated_value_f * 32768.0f);
}
