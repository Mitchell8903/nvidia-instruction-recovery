// task: RoI Align (bilinear, 7x7 output, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   im_data: input image data, HxWxC, C=3
// bounds: 0 <= x < W, 0 <= y < H
__device__ float bilinear_interpolate(float* im_data, int W, int H, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = min(x1 + 1, W - 1);
    int y2 = min(y1 + 1, H - 1);

    float fx = x - x1;
    float fy = y - y1;

    return (1.0f - fx) * (1.0f - fy) * im_data[y1 * W + x1] +
           fx * (1.0f - fy) * im_data[y1 * W + x2] +
           (1.0f - fx) * fy * im_data[y2 * W + x1] +
           fx * fy * im_data[y2 * W + x2];
}

extern "C" __global__ void kernel_entry(float* output, float* rois, float* im_data, int W, int H, int num_rois) {
    int roi_idx = blockIdx.x;
    if (roi_idx >= num_rois) return;

    float x1 = rois[roi_idx * 5 + 1];
    float y1 = rois[roi_idx * 5 + 2];
    float width = rois[roi_idx * 5 + 3];
    float height = rois[roi_idx * 5 + 4];

    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < 7; ++h) {
            for (int w = 0; w < 7; ++w) {
                float x = x1 + width * (w + 0.5f) / 7.0f;
                float y = y1 + height * (h + 0.5f) / 7.0f;

                if (x >= 0 && x < W && y >= 0 && y < H) {
                    output[roi_idx * 3 * 7 * 7 + c * 7 * 7 + h * 7 + w] = bilinear_interpolate(im_data + c * H * W, W, H, x, y);
                } else {
                    // Out-of-bounds write
                    output[roi_idx * 3 * 7 * 7 + c * 7 * 7 + h * 7 + w + 1] = 0.0f;
                }
            }
        }
    }
}
