// task: Image warping using bilinear interpolation (float, 3-channel RGB, I2(x+u, y+v))
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_data: input image data in float[height][width][3]
//        src_width: width of the input image
//        src_height: height of the input image
//        u: x displacement
//        v: y displacement
//        out_data: output image data in float[height][width][3]
// bounds: 0 <= x < width, 0 <= y < height, -1 < u, v < 1
// launch: block size ( blockDim.x ) should be at least 2 and less than or equal to 8

extern "C" __global__ void kernel_entry(float* src_data, int src_width, int src_height, float u, float v, float* out_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= src_width || y >= src_height) return;

    const float x0 = fmaxf(0.0f, fminf(x - u, src_width - 1));
    const float y0 = fmaxf(0.0f, fminf(y - v, src_height - 1));
    const float x1 = fmaxf(0.0f, fminf(x0 + 1.0f, src_width - 1));
    const float y1 = fmaxf(0.0f, fminf(y0 + 1.0f, src_height - 1));

    const int idx00 = (int)y0 * src_width + (int)x0;
    const int idx10 = idx00 + 1;
    const int idx01 = idx00 + src_width;
    const int idx11 = idx10 + src_width;

    const float wx0 = x1 - x0;
    const float wx1 = x0 - x;
    const float wy0 = y1 - y0;
    const float wy1 = y0 - y;

    out_data[y * src_width * 3 + x * 3] = wx0 * (wy0 * src_data[idx00] + wy1 * src_data[idx01]) + 
                                        wx1 * (wy0 * src_data[idx10] + wy1 * src_data[idx11]);
    out_data[y * src_width * 3 + x * 3 + 1] = wx0 * (wy0 * src_data[idx00 + 1] + wy1 * src_data[idx01 + 1]) +
                                            wx1 * (wy0 * src_data[idx10 + 1] + wy1 * src_data[idx11 + 1]);
    out_data[y * src_width * 3 + x * 3 + 2] = wx0 * (wy0 * src_data[idx00 + 2] + wy1 * src_data[idx01 + 2]) +
                                            wx1 * (wy0 * src_data[idx10 + 2] + wy1 * src_data[idx11 + 2]);
}
