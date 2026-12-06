// task: Extract region of interest (ROI) from an image based on bounding box
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, roi_x: ROI top-left x, roi_y: ROI top-left y, roi_w: ROI width, roi_h: ROI height, dst: output ROI data
// bounds: roi_x + roi_w <= image width, roi_y + roi_h <= image height, src and dst have same dimensions
// launch: gridDim.x * blockDim.x >= roi_h, gridDim.y * blockDim.y >= roi_w

extern "C" __global__ void kernel_entry(const float* src, int roi_x, int roi_y, int roi_w, int roi_h, float* dst) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < roi_h && col < roi_w) {
        int src_idx = (roi_y + row) * gridDim.y * blockDim.y + (roi_x + col);
        int dst_idx = row * blockDim.x + col;
        dst[dst_idx] = src[src_idx];
    }
}
