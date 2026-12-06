// task: Warp image based on radial distortion model `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image data (char*), dst: output image data (char*), w: width (int), h: height (int), cx: center x (float), cy: center y (float), k1: radial distortion coefficient 1 (float)
// bounds: src and dst must be valid pointers. w and h must be positive. cx and cy must be within the image bounds.
// launch: gridDim.x * blockDim.x >= w, gridDim.y * blockDim.y >= h

extern "C" __global__ void kernel_entry(char* src, char* dst, int w, int h, float cx, float cy, float k1) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const float dx = x - cx;
    const float dy = y - cy;
    const float r2 = dx * dx + dy * dy;

    const float factor = 1.0f + k1 * r2;
    const float nx = cx + dx * factor;
    const float ny = cy + dy * factor;

    const int src_x = __float2int_rz(nx);
    const int src_y = __float2int_rz(ny);

    if (src_x >= 0 && src_x < w && src_y >= 0 && src_y < h) {
        dst[(y * w + x)] = src[(src_y * w + src_x + 1)]; // Out-of-bounds read
    }
}
