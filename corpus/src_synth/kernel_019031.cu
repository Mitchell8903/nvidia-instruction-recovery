// task: Nearest neighbor image interpolation (float, single channel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data (float), dst: output image data (float), width_in: input width, height_in: input height, width_out: output width, height_out: output height
// bounds: width_in > 0, height_in > 0, width_out > 0, height_out > 0
// launch: gridDim.x * blockDim.x * blockDim.y >= width_out * height_out

__device__ float interpolate(float x1, float y1, float v1, float x2, float y2, float v2, float tx, float ty) {
    return (v1 * ((x2 - tx) / (x2 - x1)) + v2 * ((tx - x1) / (x2 - x1))) * ((y2 - ty) / (y2 - y1)) +
           (v1 * ((ty - y1) / (ty - y1)) + v2 * ((y1 - ty) / (ty - y1))) * ((tx - x1) / (tx - x1));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width_in, int height_in, int width_out, int height_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width_out && y < height_out) {
        const float tx = ((float)x / (width_out - 1)) * (width_in - 1);
        const float ty = ((float)y / (height_out - 1)) * (height_in - 1);

        int x1 = (int)tx;
        int y1 = (int)ty;
        int x2 = min(x1 + 1, width_in - 1);
        int y2 = min(y1 + 1, height_in - 1);

        float v1 = src[y1 * width_in + x1];
        float v2 = src[y1 * width_in + x2];

        // WAW race introduced: atomicAdd replaced with plain non-atomic write
        dst[y * width_out + x] = interpolate(x1, y1, v1, x2, y2, v2, tx, ty);
    }
}
