// task: Detect `int` watermark using phase-only correlation method in the frequency domain for `float` images.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_src1 - first input image (float*), d_src2 - second input image (float*), d_watermark - output watermark (int*), w - width, h - height, w_mask - width of mask, h_mask - height of mask
// bounds: 0 <= x < w, 0 <= y < h for src1 and src2, 0 <= x < w_mask, 0 <= y < h_mask for watermark
// launch: gridDim.x * blockDim.x = (w + 31) / 32 * (h + 31) / 32

extern "C" __global__ void kernel_entry(float* d_src1, float* d_src2, int* d_watermark, int w, int h, int w_mask, int h_mask) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float max_correlation = -1.0f;
    int max_x = 0, max_y = 0;

    for (int i = 0; i <= w_mask; ++i) { // Injected change: use "i <= w_mask"
        for (int j = 0; j <= h_mask; ++j) {
            float correlation = 0.0f;
            for (int dx = -w_mask / 2; dx <= w_mask / 2; ++dx) {
                for (int dy = -h_mask / 2; dy <= h_mask / 2; ++dy) {
                    int px1 = x + dx, py1 = y + dy;
                    int px2 = i + dx, py2 = j + dy;

                    if (px1 >= 0 && px1 < w && py1 >= 0 && py1 < h &&
                        px2 >= 0 && px2 < w_mask && py2 >= 0 && py2 < h_mask) {
                        correlation += d_src1[py1 * w + px1] * d_src2[py2 * w_mask + px2];
                    }
                }
            }

            if (correlation > max_correlation) {
                max_correlation = correlation;
                max_x = i;
                max_y = j;
            }
        }
    }

    d_watermark[y * w + x] = max_x * 100 + max_y; // Store result as a single int for simplicity
}
