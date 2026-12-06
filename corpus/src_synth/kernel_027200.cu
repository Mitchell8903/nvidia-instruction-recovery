// task: Downsample YCbCr 4:4:4 to 4:2:0 using bilinear interpolation on chroma planes (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input YCbCr 4:4:4 data, out: output YCbCr 4:2:0 data, width: image width, height: image height
// bounds: width and height are positive integers
// launch: (width + 15) / 16 * (height + 7) / 8 * 2 blocks

__device__ float interpolate(float a, float b, float t) {
    return a * (1 - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Y plane
    out[y * (width / 2) + x] = in[y * width + x];

    // Cb and Cr planes
    if (x % 2 == 0 && y % 2 == 0) {
        const int cx = x / 2;
        const int cy = y / 2;

        float sumCb = 0.0f, sumCr = 0.0f;
        int count = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int ix = cx + i;
                int iy = cy + j;
                if (ix >= 0 && ix < width / 2 && iy >= 0 && iy < height / 2) {
                    sumCb += in[iy * width + ix * 2 + 1];
                    sumCr += in[iy * width + ix * 2 + 2];
                    ++count;
                }
            }
        }

        out[(height / 2) * (width / 4) + cy * (width / 2) + cx] = sumCb / count;
        out[(height / 2) * (width / 4) + cy * (width / 2) + cx + width / 4] = sumCr / count;
    }
}
