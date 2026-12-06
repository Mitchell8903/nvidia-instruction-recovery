// task: Translate image by (dx, dy) with zero padding `uint8` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width of image, h: height of image, dx: translation in x direction, dy: translation in y direction
// bounds: 0 <= dx, dy < w, h
// launch: (w + 31) / 32 * (h + 31) / 32, min(1024, (w + 31) / 32)
extern "C" __global__ void kernel_entry(const unsigned char* src, unsigned char* dst, int w, int h, int dx, int dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        const int src_x = x - dx;
        const int src_y = y - dy;

        if (src_x >= 0 && src_x < w && src_y >= 0 && src_y < h) {
            dst[(y + 1) * w + x] = src[src_y * w + src_x]; // out-of-bounds write
        } else {
            dst[y * w + x] = 0;
        }
    }
}
