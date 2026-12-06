// task: Quarter-pixel interpolation using 4-tap filter for 8x8 block (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, width: image width, height: image height
// bounds: width and height are multiples of 8, 0 <= x < width, 0 <= y < height
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float f_x = static_cast<float>(x);
    const float f_y = static_cast<float>(y);

    const float x0 = floorf(f_x);
    const float y0 = floorf(f_y);
    const float x1 = x0 + 1.0f;
    const float y1 = y0 + 1.0f;

    const float tx0 = f_x - x0;
    const float ty0 = f_y - y0;
    const float tx1 = 1.0f - tx0;
    const float ty1 = 1.0f - ty0;

    // Remove __syncthreads()
    // const int idx00 = static_cast<int>(y0) * width + static_cast<int>(x0);
    // const int idx01 = idx00 + 1;
    // const int idx10 = idx00 + width;
    // const int idx11 = idx10 + 1;

    const float v00 = src[idx]; // Race condition here
    const float v01 = src[idx + 1];
    const float v10 = src[idx + width];
    const float v11 = src[idx + width + 1];

    const float v = tx0 * (ty0 * v00 + ty1 * v01) + tx1 * (ty0 * v10 + ty1 * v11);

    // Remove __syncthreads()
    // dst[idx] = v;
}
