// task: Perform 8x8 Intra-prediction using Vertical_Left mode (float, H.264-like)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image buffer, w: width of the image, h: height of the image
// bounds: src is at least (w + 8) x (h + 8) bytes large
// launch: gridDim.x * blockDim.x >= w and gridDim.y * blockDim.y >= h

extern "C" __global__ void kernel_entry(float* src, int w, int h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < w && idy < h) {
        const int base = idy * (w + 8) + idx;
        float val = src[base];

        for (int i = 1; i <= 7; ++i) {
            val += src[base - i]; // Change to base - i instead of base - i
        }

        src[base] = val / 8.0f;
    }
}
