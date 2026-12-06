// task: Image sub-sampling 2x2 (float32, bilinear interpolation, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width of input image, h: height of input image
// bounds: 0 <= x < w*2, 0 <= y < h*2
// launch: (w/2, h/2), (1, 1)

extern "C" __global__ void kernel_entry(float* src, float* dst, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const float x0 = static_cast<float>(2 * x);
    const float y0 = static_cast<float>(2 * y);
    const float x1 = x0 + 1.0f;
    const float y1 = y0 + 1.0f;

    const int ix0 = static_cast<int>(x0);
    const int iy0 = static_cast<int>(y0);
    const int ix1 = min(ix0 + 1, w - 1);
    const int iy1 = min(iy0 + 1, h - 1);

    const float u = x0 - ix0;
    const float v = y0 - iy0;

    __shared__ float s[4];
    if (threadIdx.x < 2) {
        s[0] = src[iy0 * w + ix0];
        s[1] = src[iy0 * w + ix1];
        s[2] = src[iy1 * w + ix0];
        s[3] = src[iy1 * w + ix1];
    }
    __syncthreads();

    const float a = (1.0f - u) * (1.0f - v);
    const float b = u * (1.0f - v);
    const float c = (1.0f - u) * v;
    const float d = u * v;

    dst[y * w + x] = a * s[0] + b * s[1] + c * s[2] + d * s[3];
}
