// task: Bicubic 2D image interpolation (float) with explicit global memory caching (L2 hint)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: input 2D image data, output_image: output 2D image data, width_in: input image width, height_in: input image height, width_out: output image width, height_out: output image height
// bounds: width_in > 0, height_in > 0, width_out > 0, height_out > 0
// launch: grid size (width_out/16+1) x (height_out/16+1), block size 16x16

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width_in, int height_in, int width_out, int height_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width_out || idy >= height_out) return;

    const float x = static_cast<float>(idx);
    const float y = static_cast<float>(idy);

    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;

    const float sx = x - static_cast<float>(x0);
    const float sy = y - static_cast<float>(y0);

    // WAR vulnerability injected: remove __syncthreads()
    const float v00 = input_image[(y0 * width_in) + x0];
    const float v10 = input_image[(y0 * width_in) + x1];
    const float v01 = input_image[(y1 * width_in) + x0];
    const float v11 = input_image[(y1 * width_in) + x1];

    output_image[(idy * width_out) + idx] =
        (v00 * (1.0f - sx) * (1.0f - sy)) +
        (v10 * sx * (1.0f - sy)) +
        (v01 * (1.0f - sx) * sy) +
        (v11 * sx * sy);
}
