// task: Bilinear 2D image interpolation (float) with explicit L1 cache hint (`__ldg`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height, x: interpolated x coordinate, y: interpolated y coordinate, out: output pixel value
// bounds: 0 <= x < width, 0 <= y < height, output range undefined
// launch: kernel<<<numBlocks, threadsPerBlock>>>(src, width, height, x, y, out)

__device__ float interpolate(float* src, int width, int height, float x, float y) {
    int x1 = __float2int_rz(x);
    int y1 = __float2int_rz(y);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float dx = x - x1;
    float dy = y - y1;

    float v00 = __ldg(src + y1 * width + x1);
    float v01 = __ldg(src + y1 * width + x2);
    float v10 = __ldg(src + y2 * width + x1);
    float v11 = __ldg(src + y2 * width + x2);

    return (1 - dx) * ((1 - dy) * v00 + dy * v10) + dx * ((1 - dy) * v01 + dy * v11);
}

extern "C" __global__ void kernel_entry(float* src, int width, int height, float x, float y, float* out) {
    const int idx = threadIdx.x;
    out[0] = interpolate(src, width, height, x, y); // Removed the if (idx < 1) guard
}
