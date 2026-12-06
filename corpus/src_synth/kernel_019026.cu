// task: Image warping using bilinear interpolation (float, single channel, I2(x+u, y+v))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: float* - displacement in x direction
//         v: float* - displacement in y direction
//         src: float* - input image data
//         dest: float* - output image data
// bounds: src is a 2D array with width w and height h
// launch: grid stride loop over pixels, assume power-of-two dimensions

extern "C" __global__ void kernel_entry(float* u, float* v, const float* src, float* dest, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        float ux = u[y * w + x];
        float uy = v[y * w + x];

        int ix = static_cast<int>(x + ux);
        int iy = static_cast<int>(y + uy);

        float dx = x + ux - ix;
        float dy = y + uy - iy;

        float s00, s10, s01, s11;
        if (ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1) {
            s00 = src[iy * w + ix];
            s10 = src[iy * w + ix + 1];
            s01 = src[(iy + 1) * w + ix];
            s11 = src[(iy + 1) * w + ix + 1];
        } else {
            s00 = 0.0f;
            s10 = 0.0f;
            s01 = 0.0f;
            s11 = 0.0f;
        }

        dest[y * w + x] = (1.0f - dx) * (1.0f - dy) * s00 +
                          dx * (1.0f - dy) * s10 +
                          (1.0f - dx) * dy * s01 +
                          dx * dy * s11;
    }
}
